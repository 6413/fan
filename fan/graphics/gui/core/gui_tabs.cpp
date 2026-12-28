// Tab bars: the ones of a window and the ones of docked windows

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
#include <algorithm>

module fan.graphics.gui.core;

// what the layout keeps besides the shared part. Every bar is made here
struct OwnTabBar : ImGuiTabBar
{
    float ScrollSpeed = 0.0f, ScrollJump = 0.0f;           // jump: how far away the wanted tab was
    float ScrollMinX = 0.0f, ScrollMaxX = 0.0f;            // the middle tabs are cut here
    float SpacingY = 0.0f;
    int   TabsActive = 0;
};
static OwnTabBar* Own(ImGuiTabBar* bar) { return (OwnTabBar*)bar; }

// leading tabs, middle ones, trailing ones
struct TabSection { int Count = 0; float Width = 0.0f, Spacing = 0.0f; float Total() const { return Width + Spacing; } };
struct TabShrink { int Index; float Width, First; };

static int  SectionOf(const ImGuiTabItem& tab) { return (tab.Flags & ImGuiTabItemFlags_Leading) ? 0 : (tab.Flags & ImGuiTabItemFlags_Trailing) ? 2 : 1; }
static bool IsMiddle(const ImGuiTabItem& tab) { return (tab.Flags & ImGuiTabItemFlags_SectionMask_) == 0; }
static bool IsButton(const ImGuiTabItem& tab) { return (tab.Flags & ImGuiTabItemFlags_Button) != 0; }

namespace ImGui
{
    // also used by gui_dock.cpp
    ImGuiTabBar* TabBarCreate() { return IM_NEW<OwnTabBar>(); }
    void TabBarCloseTab(ImGuiTabBar* bar, ImGuiTabItem* tab);
    void TabItemLabel(ImDrawList* list, const ImRect& bb, ImGuiTabItemFlags flags, ImVec2 padding, const char* label, ImGuiID tab_id, ImGuiID close_id, bool visible, bool* closed, bool* clipped);
}

ImGuiTabItem* ImGui::TabBarFindTabByID(ImGuiTabBar* bar, ImGuiID id)
{
    if (id != 0)
        for (ImGuiTabItem& tab : bar->Tabs)
            if (tab.ID == id)
                return &tab;
    return NULL;
}

const char* ImGui::TabBarGetTabName(ImGuiTabBar* bar, ImGuiTabItem* tab)
{
    if (tab->Window)
        return tab->Window->Name;
    return tab->NameOffset == -1 ? "N/A" : bar->TabsNames.Data + tab->NameOffset;
}

void ImGui::TabBarAddTab(ImGuiTabBar* bar, ImGuiTabItemFlags flags, ImGuiWindow* window)
{
    ImGuiTabItem tab;
    tab.ID = window->TabId;
    tab.Flags = flags | (window->HasCloseButton ? 0 : ImGuiTabItemFlags_NoCloseButton);
    tab.LastFrameVisible = bar->CurrFrameVisible != -1 ? bar->CurrFrameVisible : GImGui->FrameCount - 1;
    tab.Window = window;
    bar->Tabs.push_back(tab);
}

static void ForgetTab(ImGuiTabBar* bar, ImGuiID id)
{
    if (bar->VisibleTabId == id)      bar->VisibleTabId = 0;
    if (bar->SelectedTabId == id)     bar->SelectedTabId = 0;
    if (bar->NextSelectedTabId == id) bar->NextSelectedTabId = 0;
}

void ImGui::TabBarRemoveTab(ImGuiTabBar* bar, ImGuiID id)
{
    if (ImGuiTabItem* tab = TabBarFindTabByID(bar, id))
        bar->Tabs.erase(tab);
    ForgetTab(bar, id);
}

void ImGui::TabBarCloseTab(ImGuiTabBar* bar, ImGuiTabItem* tab)
{
    if (IsButton(*tab))
        return;
    if (tab->Flags & (ImGuiTabItemFlags_UnsavedDocument | ImGuiTabItemFlags_NoAssumedClosure))
    {
        // the program asks first: show what it asks about
        if (bar->VisibleTabId != tab->ID)
            bar->NextSelectedTabId = tab->ID;
        return;
    }
    // gone at once, not a frame later
    tab->WantClose = true;
    if (bar->VisibleTabId == tab->ID)
    {
        tab->LastFrameVisible = -1;
        bar->SelectedTabId = bar->NextSelectedTabId = 0;
    }
}

ImVec2 ImGui::TabItemCalcSize(const char* label, bool has_close_button_or_mark)
{
    ImGuiContext& g = *GImGui;
    const ImVec2 text = CalcTextSize(label, NULL, true), pad = g.Style.FramePadding;
    const float extra = has_close_button_or_mark ? g.Style.ItemInnerSpacing.x + g.FontSize : 1.0f;
    return ImVec2(ImMin(text.x + pad.x + pad.x + extra, g.FontSize * 20.0f), text.y + pad.y * 2.0f);
}

//------------------------------------------------------- moving tabs

void ImGui::TabBarQueueReorderFromMousePos(ImGuiTabBar* bar, ImGuiTabItem* tab, ImVec2 mouse)
{
    if (!(bar->Flags & ImGuiTabBarFlags_Reorderable))
        return;
    const float gap = GImGui->Style.ItemInnerSpacing.x;
    const float x = bar->BarRect.Min.x - (IsMiddle(*tab) ? bar->ScrollTarget : 0.0f);
    const int dir = x + tab->Offset > mouse.x ? -1 : 1;
    const int from = bar->Tabs.index_from_ptr(tab);
    int to = from;
    // the furthest tab on that side the mouse has gone past
    for (int i = from; i >= 0 && i < bar->Tabs.Size; i += dir)
    {
        const ImGuiTabItem& over = bar->Tabs[i];
        if ((over.Flags & ImGuiTabItemFlags_NoReorder) || SectionOf(over) != SectionOf(*tab))
            break;
        to = i;
        if (dir < 0 ? mouse.x > x + over.Offset - gap : mouse.x < x + over.Offset + over.Width + gap)
            break;
    }
    if (to != from)
    {
        bar->ReorderRequestTabId = tab->ID;
        bar->ReorderOffset = to - from;
    }
}

static bool MoveRequestedTab(ImGuiTabBar* bar)
{
    ImGuiTabItem* tab = ImGui::TabBarFindTabByID(bar, bar->ReorderRequestTabId);
    if (tab == NULL || (tab->Flags & ImGuiTabItemFlags_NoReorder))
        return false;
    const int from = bar->Tabs.index_from_ptr(tab), to = from + bar->ReorderOffset;
    if (to < 0 || to >= bar->Tabs.Size)
        return false;
    const ImGuiTabItem& other = bar->Tabs[to];
    if ((other.Flags & ImGuiTabItemFlags_NoReorder) || SectionOf(other) != SectionOf(*tab))
        return false;
    ImGuiTabItem* t = bar->Tabs.Data;
    if (to > from)
        std::rotate(t + from, t + from + 1, t + to + 1);
    else
        std::rotate(t + to, t + from, t + from + 1);
    if (bar->Flags & ImGuiTabBarFlags_SaveSettings)
        ImGui::MarkIniSettingsDirty();
    return true;
}

//------------------------------------------------------- layout

// takes from the widest ones first, until they are as wide as the next
static void ShrinkTabs(TabShrink* items, int count, float excess)
{
    if (count == 1)
    {
        items[0].Width = ImMax(items[0].Width - excess, 1.0f);
        return;
    }
    std::sort(items, items + count, [](const TabShrink& a, const TabShrink& b)
    {
        return a.Width != b.Width ? a.Width > b.Width : a.Index > b.Index;
    });
    int same = 1;
    while (excess > 0.0f && same < count)
    {
        while (same < count && items[0].Width <= items[same].Width)
            same++;
        const float most = same < count ? items[0].Width - items[same].Width : items[0].Width - 1.0f;
        if (most <= 0.0f)
            break;
        const float each = ImMin(excess / same, most);
        for (int i = 0; i < same; i++)
            items[i].Width -= each;
        excess -= each * same;
    }
    // whole pixels, what is left over goes to the first ones
    float rest = 0.0f;
    for (int i = 0; i < count; i++)
    {
        const float whole = ImTrunc(items[i].Width);
        rest += items[i].Width - whole;
        items[i].Width = whole;
    }
    while (rest > 0.0f)
    {
        const float before = rest;
        for (int i = 0; i < count && rest > 0.0f; i++)
        {
            const float add = ImMin(items[i].First - items[i].Width, 1.0f);
            items[i].Width += add;
            rest -= add;
        }
        if (rest == before)
            break;
    }
}

static float ClampScroll(ImGuiTabBar* bar, float x) { return ImMax(ImMin(x, bar->WidthAllTabs - bar->BarRect.GetWidth()), 0.0f); }

static void PushDimButtons()
{
    ImVec4 col = GImGui->Style.Colors[ImGuiCol_Text];
    col.w *= 0.5f;
    ImGui::PushStyleColor(ImGuiCol_Text, col);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
}

// < > at the end of a bar that is too short. Gives the tab to go to
static ImGuiTabItem* ScrollButtons(ImGuiTabBar* bar)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    const ImVec2 size(g.FontSize - 2.0f, g.FontSize + g.Style.FramePadding.y * 2.0f), old_pos = window->DC.CursorPos;
    const float old_delay = g.IO.KeyRepeatDelay, old_rate = g.IO.KeyRepeatRate;
    int dir = 0;
    PushDimButtons();
    ImGui::PushItemFlag(ImGuiItemFlags_ButtonRepeat, true);
    g.IO.KeyRepeatDelay = 0.250f;
    g.IO.KeyRepeatRate = 0.200f;
    const float x = ImMax(bar->BarRect.Min.x, bar->BarRect.Max.x - size.x * 2.0f);
    window->DC.CursorPos = ImVec2(x, bar->BarRect.Min.y);
    if (ImGui::ArrowButtonEx("##<", ImGuiDir_Left, size, ImGuiButtonFlags_PressedOnClick))
        dir = -1;
    window->DC.CursorPos = ImVec2(x + size.x, bar->BarRect.Min.y);
    if (ImGui::ArrowButtonEx("##>", ImGuiDir_Right, size, ImGuiButtonFlags_PressedOnClick))
        dir = 1;
    g.IO.KeyRepeatDelay = old_delay;
    g.IO.KeyRepeatRate = old_rate;
    ImGui::PopItemFlag();
    ImGui::PopStyleColor(2);
    window->DC.CursorPos = old_pos;
    bar->BarRect.Max.x -= size.x * 2.0f + 1.0f;

    ImGuiTabItem* selected = dir ? ImGui::TabBarFindTabByID(bar, bar->SelectedTabId) : NULL;
    if (selected == NULL)
        return NULL;
    // the next one that is not a button, else the last button before the end
    int at = bar->Tabs.index_from_ptr(selected);
    while (at + dir >= 0 && at + dir < bar->Tabs.Size)
    {
        at += dir;
        if (!IsButton(bar->Tabs[at]))
            break;
    }
    return &bar->Tabs[at];
}

// a list of all tabs before the first one
static ImGuiTabItem* TabListButton(ImGuiTabBar* bar)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    const ImVec2 old_pos = window->DC.CursorPos;
    window->DC.CursorPos = ImVec2(bar->BarRect.Min.x - g.Style.FramePadding.y, bar->BarRect.Min.y);
    bar->BarRect.Min.x += g.FontSize + g.Style.FramePadding.y;
    PushDimButtons();
    const bool open = ImGui::BeginCombo("##v", NULL, ImGuiComboFlags_NoPreview | ImGuiComboFlags_HeightLargest);
    ImGui::PopStyleColor(2);
    ImGuiTabItem* picked = NULL;
    if (open)
    {
        for (ImGuiTabItem& tab : bar->Tabs)
            if (!IsButton(tab) && ImGui::Selectable(ImGui::TabBarGetTabName(bar, &tab), bar->SelectedTabId == tab.ID))
                picked = &tab;
        ImGui::EndCombo();
    }
    window->DC.CursorPos = old_pos;
    return picked;
}

static void ScrollToTab(ImGuiTabBar* bar, ImGuiID id, const TabSection* s)
{
    ImGuiTabItem* tab = ImGui::TabBarFindTabByID(bar, id);
    if (tab == NULL || !IsMiddle(*tab))
        return;
    // a bit of the next one shows too
    const float margin = GImGui->FontSize;
    const int order = bar->Tabs.index_from_ptr(tab);
    const float x1 = tab->Offset - s[0].Width + (order > s[0].Count - 1 ? -margin : 0.0f);
    const float x2 = tab->Offset - s[0].Width + tab->Width + (order + 1 < bar->Tabs.Size - s[2].Count ? margin : 1.0f);
    Own(bar)->ScrollJump = 0.0f;
    if (bar->ScrollTarget > x1 || x2 - x1 >= bar->Room)
    {
        Own(bar)->ScrollJump = ImMax(bar->ScrollAnim - x2, 0.0f);
        bar->ScrollTarget = x1;
    }
    else if (bar->ScrollTarget < x2 - bar->Room)
    {
        Own(bar)->ScrollJump = ImMax(x1 - bar->Room - bar->ScrollAnim, 0.0f);
        bar->ScrollTarget = x2 - bar->Room;
    }
}

// once a frame, before the first tab
static void TabBarLayout(ImGuiTabBar* bar)
{
    ImGuiContext& g = *GImGui;
    const float gap = g.Style.ItemInnerSpacing.x;
    bar->WantLayout = false;

    // drop the ones that were not there last frame, leading ones first and trailing ones last
    TabSection s[3];
    int kept = 0;
    bool sorted = true;
    for (int i = 0; i < bar->Tabs.Size; i++)
    {
        if (bar->Tabs[i].LastFrameVisible < bar->PrevFrameVisible || bar->Tabs[i].WantClose)
        {
            ForgetTab(bar, bar->Tabs[i].ID);
            continue;
        }
        if (kept != i)
            bar->Tabs[kept] = bar->Tabs[i];
        const int section = SectionOf(bar->Tabs[kept]);
        if (kept > 0 && section < SectionOf(bar->Tabs[kept - 1]))
            sorted = false;
        s[section].Count++;
        kept++;
    }
    bar->Tabs.resize(kept);
    if (!sorted)
        std::stable_sort(bar->Tabs.begin(), bar->Tabs.end(), [](const ImGuiTabItem& a, const ImGuiTabItem& b) { return SectionOf(a) < SectionOf(b); });
    s[0].Spacing = s[0].Count > 0 && s[1].Count + s[2].Count > 0 ? gap : 0.0f;
    s[1].Spacing = s[1].Count > 0 && s[2].Count > 0 ? gap : 0.0f;

    // what was asked for since
    ImGuiID scroll_to = 0;
    if (bar->NextSelectedTabId)
    {
        scroll_to = bar->SelectedTabId = bar->NextSelectedTabId;
        bar->NextSelectedTabId = 0;
    }
    if (bar->ReorderRequestTabId)
    {
        if (MoveRequestedTab(bar) && bar->ReorderRequestTabId == bar->SelectedTabId)
            scroll_to = bar->ReorderRequestTabId;
        bar->ReorderRequestTabId = 0;
    }
    if (bar->Flags & ImGuiTabBarFlags_TabListPopupButton)
        if (ImGuiTabItem* tab = TabListButton(bar))
            scroll_to = bar->SelectedTabId = tab->ID;

    // the width each wants. The middle ones are last in the list, they shrink apart from the others
    static ImVector<TabShrink> shrink;
    shrink.resize(bar->Tabs.Size);
    int shrink_at[3] = { 0, s[0].Count + s[2].Count, s[0].Count };
    ImGuiTabItem* recent = NULL;
    bool found_selected = false;
    int last_section = -1;
    for (int i = 0; i < bar->Tabs.Size; i++)
    {
        ImGuiTabItem& tab = bar->Tabs[i];
        if (!IsButton(tab) && (recent == NULL || recent->LastFrameSelected < tab.LastFrameSelected))
            recent = &tab;
        found_selected |= tab.ID == bar->SelectedTabId;
        if (scroll_to == 0 && g.NavJustMovedToId == tab.ID)
            scroll_to = tab.ID;
        const bool button_or_mark = !(tab.Flags & ImGuiTabItemFlags_NoCloseButton) || (tab.Flags & ImGuiTabItemFlags_UnsavedDocument);
        tab.ContentWidth = tab.RequestedWidth >= 0.0f ? tab.RequestedWidth : ImGui::TabItemCalcSize(ImGui::TabBarGetTabName(bar, &tab), button_or_mark).x;
        tab.Width = ImMax(tab.ContentWidth, 1.0f);
        const int section = SectionOf(tab);
        s[section].Width += tab.ContentWidth + (section == last_section ? gap : 0.0f);
        last_section = section;
        shrink[shrink_at[section]++] = { i, tab.ContentWidth, tab.ContentWidth };
    }
    bar->WidthAllTabsIdeal = s[0].Total() + s[1].Total() + s[2].Total();

    if (bar->WidthAllTabsIdeal > bar->BarRect.GetWidth() && bar->Tabs.Size > 1 && !(bar->Flags & ImGuiTabBarFlags_NoTabListScrollingButtons) && (bar->Flags & ImGuiTabBarFlags_FittingPolicyScroll))
        if (ImGuiTabItem* tab = ScrollButtons(bar))
        {
            scroll_to = tab->ID;
            if (!IsButton(*tab))
                bar->SelectedTabId = scroll_to;
        }

    // too wide: the middle ones give in, or the others once there is no room for the middle at all
    const float width = bar->BarRect.GetWidth(), sides = s[0].Total() + s[2].Total();
    const bool middle_fits = sides < width;
    const float excess = middle_fits ? ImMax(s[1].Total() - (width - s[0].Total() - s[2].Total()), 0.0f) : sides - width;
    if (excess >= 1.0f && ((bar->Flags & ImGuiTabBarFlags_FittingPolicyResizeDown) || !middle_fits))
    {
        const int first = middle_fits ? s[0].Count + s[2].Count : 0, count = middle_fits ? s[1].Count : s[0].Count + s[2].Count;
        ShrinkTabs(shrink.Data + first, count, excess);
        for (int i = first; i < first + count; i++)
        {
            ImGuiTabItem& tab = bar->Tabs[shrink[i].Index];
            const float w = ImMax(1.0f, IM_TRUNC(shrink[i].Width));
            s[SectionOf(tab)].Width -= tab.Width - w;
            tab.Width = w;
        }
    }

    // places
    float x = 0.0f;
    int at = 0;
    bar->WidthAllTabs = 0.0f;
    for (int section = 0; section < 3; section++)
    {
        if (section == 2)
            x = ImMin(ImMax(0.0f, bar->BarRect.GetWidth() - s[2].Width), x);
        for (int i = 0; i < s[section].Count; i++)
        {
            ImGuiTabItem& tab = bar->Tabs[at++];
            tab.Offset = x;
            tab.NameOffset = -1;
            x += tab.Width + (i < s[section].Count - 1 ? gap : 0.0f);
        }
        bar->WidthAllTabs += ImMax(s[section].Total(), 0.0f);
        x += s[section].Spacing;
    }
    bar->TabsNames.resize(0);
    bar->Room = bar->BarRect.GetWidth() - s[0].Width - s[2].Width - s[1].Spacing;

    // a closed one gives way to the one selected before it
    if (!found_selected)
        bar->SelectedTabId = 0;
    if (bar->SelectedTabId == 0 && bar->NextSelectedTabId == 0 && recent)
        scroll_to = bar->SelectedTabId = recent->ID;
    bar->VisibleTabId = bar->SelectedTabId;
    bar->VisibleTabWasSubmitted = false;

    OwnTabBar* own = Own(bar);
    if (scroll_to)
        ScrollToTab(bar, scroll_to, s);
    else if ((bar->Flags & ImGuiTabBarFlags_FittingPolicyScroll) && ImGui::IsMouseHoveringRect(bar->BarRect.Min, bar->BarRect.Max, true) && ImGui::IsWindowContentHoverable(g.CurrentWindow))
    {
        // the wheel sideways, or with shift. The window below does not get it
        const ImGuiKey key = g.IO.KeyShift ? ImGuiKey_MouseWheelY : ImGuiKey_MouseWheelX;
        const float wheel = g.IO.KeyShift ? g.IO.MouseWheel : g.IO.MouseWheelH;
        const ImGuiID owner = g.KeyOwner[key - ImGuiKey_NamedKey_BEGIN];
        if (wheel != 0.0f && (owner == bar->ID || owner == ImGuiKeyOwner_NoOwner))
        {
            own->ScrollJump = 0.0f;
            bar->ScrollTarget = ClampScroll(bar, bar->ScrollTarget - wheel * bar->Room / 3.0f);
        }
        ImGui::SetKeyOwner(key, bar->ID);
    }
    bar->ScrollAnim = ClampScroll(bar, bar->ScrollAnim);
    bar->ScrollTarget = ClampScroll(bar, bar->ScrollTarget);
    if (bar->ScrollAnim != bar->ScrollTarget)
    {
        const float left = bar->ScrollTarget - bar->ScrollAnim;
        own->ScrollSpeed = ImMax(ImMax(own->ScrollSpeed, 70.0f * g.FontSize), ImFabs(left) / 0.3f);
        const float step = g.IO.DeltaTime * own->ScrollSpeed;
        if (bar->PrevFrameVisible + 1 < g.FrameCount || own->ScrollJump > 10.0f * g.FontSize || ImFabs(left) <= step)
            bar->ScrollAnim = bar->ScrollTarget;
        else
            bar->ScrollAnim += left < 0.0f ? -step : step;
    }
    else
        own->ScrollSpeed = 0.0f;
    own->ScrollMinX = bar->BarRect.Min.x + s[0].Total();
    own->ScrollMaxX = bar->BarRect.Max.x - s[2].Width - s[1].Spacing;

    ImGuiWindow* window = g.CurrentWindow;
    window->DC.CursorPos = bar->BarRect.Min;
    ImGui::ItemSize(ImVec2(bar->WidthAllTabs, bar->BarRect.GetHeight()), bar->FramePadding.y);
    window->DC.IdealMaxPos.x = ImMax(window->DC.IdealMaxPos.x, bar->BarRect.Min.x + bar->WidthAllTabsIdeal);
}

//------------------------------------------------------- the bar

bool ImGui::BeginTabBar(const char* str_id, ImGuiTabBarFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    const ImGuiID id = window->GetID(str_id);
    ImGuiTabBar* bar = NULL;
    for (ImGuiTabBar* b : g.TabBars)
        if (b->ID == id)
            bar = b;
    if (bar == NULL)
    {
        bar = TabBarCreate();
        bar->ID = id;
        g.TabBars.push_back(bar);
    }
    // the line goes half way into the window's padding, by last frame's place
    const float out = IM_TRUNC(window->WindowPadding.x * 0.5f);
    bar->SeparatorMinX = bar->BarRect.Min.x - out;
    bar->SeparatorMaxX = bar->BarRect.Max.x + out;
    const ImVec2 pos = window->DC.CursorPos;
    return BeginTabBarEx(bar, ImRect(pos.x, pos.y, window->WorkRect.Max.x, pos.y + g.FontSize + g.Style.FramePadding.y * 2), flags | ImGuiTabBarFlags_IsFocused);
}

bool ImGui::BeginTabBarEx(ImGuiTabBar* bar, const ImRect& bb, ImGuiTabBarFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    OwnTabBar* own = Own(bar);
    const bool of_dock = (flags & ImGuiTabBarFlags_DockNode) != 0;
    if (!of_dock)
        PushOverrideID(bar->ID);
    g.TabBarStack.push_back(bar);
    g.CurrentTabBar = bar;
    bar->Window = window;
    bar->BackupCursorPos = window->DC.CursorPos;

    // the same bar again in one frame: more tabs for it
    if (bar->CurrFrameVisible == g.FrameCount)
    {
        window->DC.CursorPos = ImVec2(bar->BarRect.Min.x, bar->BarRect.Max.y + own->SpacingY);
        bar->BeginCount++;
        return true;
    }

    // tabs keep the program's order unless the user moves them
    const ImGuiTabBarFlags reorder = flags & ImGuiTabBarFlags_Reorderable;
    if (!of_dock && (reorder != (bar->Flags & ImGuiTabBarFlags_Reorderable) || (bar->TabsAddedNew && !reorder)))
        std::stable_sort(bar->Tabs.begin(), bar->Tabs.end(), [](const ImGuiTabItem& a, const ImGuiTabItem& b) { return a.BeginOrder < b.BeginOrder; });
    bar->TabsAddedNew = false;
    if (!(flags & ImGuiTabBarFlags_FittingPolicyMask_))
        flags |= ImGuiTabBarFlags_FittingPolicyDefault_;
    bar->Flags = flags;
    bar->BarRect = bb;
    bar->WantLayout = true;
    bar->PrevFrameVisible = bar->CurrFrameVisible;
    bar->CurrFrameVisible = g.FrameCount;
    bar->PrevContentsHeight = bar->CurrContentsHeight;
    bar->CurrContentsHeight = 0.0f;
    bar->FramePadding = g.Style.FramePadding;
    bar->LastTabItemIdx = -1;
    bar->BeginCount = 1;
    own->SpacingY = g.Style.ItemSpacing.y;
    own->TabsActive = 0;
    window->DC.CursorPos = ImVec2(bb.Min.x, bb.Max.y + own->SpacingY);
    if (g.Style.TabBarBorderSize > 0.0f)
        window->DrawList->AddRectFilled(ImVec2(bar->SeparatorMinX, bb.Max.y - g.Style.TabBarBorderSize), ImVec2(bar->SeparatorMaxX, bb.Max.y), GetColorU32((flags & ImGuiTabBarFlags_IsFocused) ? ImGuiCol_TabSelected : ImGuiCol_TabDimmedSelected));
    return true;
}

void ImGui::EndTabBar()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    ImGuiTabBar* bar = g.CurrentTabBar;
    if (window->SkipItems || bar == NULL)
        return;
    if (bar->WantLayout)
        TabBarLayout(bar);

    // a tab that was not drawn this frame keeps the height of the last one, nothing jumps
    if (bar->VisibleTabWasSubmitted || bar->VisibleTabId == 0 || bar->PrevFrameVisible + 1 < g.FrameCount)
    {
        bar->CurrContentsHeight = ImMax(window->DC.CursorPos.y - bar->BarRect.Max.y, bar->CurrContentsHeight);
        window->DC.CursorPos.y = bar->BarRect.Max.y + bar->CurrContentsHeight;
    }
    else
        window->DC.CursorPos.y = bar->BarRect.Max.y + bar->PrevContentsHeight;
    if (bar->BeginCount > 1)
        window->DC.CursorPos = bar->BackupCursorPos;
    bar->LastTabItemIdx = -1;
    if (!(bar->Flags & ImGuiTabBarFlags_DockNode))
        PopID();
    g.TabBarStack.pop_back();
    g.CurrentTabBar = g.TabBarStack.empty() ? NULL : g.TabBarStack.back();
}

//------------------------------------------------------- a tab

bool ImGui::BeginTabItem(const char* label, bool* p_open, ImGuiTabItemFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiTabBar* bar = g.CurrentTabBar;
    if (GetCurrentWindow()->SkipItems || bar == NULL)
        return false;
    const bool visible = TabItemEx(bar, label, p_open, flags, NULL);
    if (visible && !(flags & ImGuiTabItemFlags_NoPushId))
        PushOverrideID(bar->Tabs[bar->LastTabItemIdx].ID);
    return visible;
}

void ImGui::EndTabItem()
{
    ImGuiTabBar* bar = GImGui->CurrentTabBar;
    if (GetCurrentWindow()->SkipItems || bar == NULL || bar->LastTabItemIdx < 0)
        return;
    if (!(bar->Tabs[bar->LastTabItemIdx].Flags & ImGuiTabItemFlags_NoPushId))
        PopID();
}

// the tab is held and the mouse moves: along the bar it changes places, away from it the window comes out
static void DragTab(ImGuiTabBar* bar, ImGuiTabItem* tab, const ImRect& bb, ImGuiWindow* docked)
{
    ImGuiContext& g = *GImGui;
    const ImVec2 mouse = g.IO.MousePos;
    int dir = 0;
    float out_x = 0.0f;
    if (!g.DragDropActive && ((bar->Flags & ImGuiTabBarFlags_Reorderable) || docked))
    {
        if (g.IO.MouseDelta.x < 0.0f && mouse.x < bb.Min.x)
            dir = -1, out_x = bb.Min.x - mouse.x;
        else if (g.IO.MouseDelta.x > 0.0f && mouse.x > bb.Max.x)
            dir = 1, out_x = mouse.x - bb.Max.x;
        if (dir)
            ImGui::TabBarQueueReorderFromMousePos(bar, tab, mouse);
    }
    if (docked == NULL || (docked->Flags & ImGuiWindowFlags_NoMove) || (docked->DockNode && (docked->DockNode->MergedFlags & ImGuiDockNodeFlags_NoUndocking)))
        return;

    // further up or down once the mouse has gone far along the bar
    static float far_x = 0.0f;
    static double far_since = -1.0;
    if (far_since != g.IO.MouseClickedTime[0])
        far_since = g.IO.MouseClickedTime[0], far_x = 0.0f;
    far_x = ImMax(far_x, ImFabs(mouse.x - g.IO.MouseClickedPos[0].x));
    const float size = g.FontSize;
    const float need_y = size * 1.5f + ImClamp((far_x - size * 2.0f) * 0.20f, 0.0f, size * 4.0f);
    const int order = bar->Tabs.index_from_ptr(tab);
    const bool past_end = out_x > size * 2.2f && ((dir < 0 && order == 0) || (dir > 0 && order == bar->Tabs.Size - 1));
    if (!(g.DragDropActive && g.DragDropPayload.SourceId == tab->ID) && ImMax(bb.Min.y - mouse.y, mouse.y - bb.Max.y) < need_y && !past_end)
        return;
    extern void DockQueueUndockWindow(ImGuiWindow* window);
    DockQueueUndockWindow(docked);
    g.MovingWindow = docked;
    ImGui::SetActiveID(docked->MoveId, docked);
    g.ActiveIdClickOffset -= docked->Pos - bb.Min;
}

bool ImGui::TabItemEx(ImGuiTabBar* bar, const char* label, bool* p_open, ImGuiTabItemFlags flags, ImGuiWindow* docked)
{
    ImGuiContext& g = *GImGui;
    if (bar->WantLayout)
    {
        const auto next = g.NextItemData;
        TabBarLayout(bar);
        g.NextItemData = next;
    }
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = docked ? docked->TabId : window->GetID(label);
    if (docked)
        KeepAliveID(id);
    if (p_open && !*p_open)
    {
        ItemAdd(ImRect(), id, NULL, ImGuiItemFlags_NoNav);
        return false;
    }
    if (flags & ImGuiTabItemFlags_NoCloseButton)
        p_open = NULL;
    else if (p_open == NULL)
        flags |= ImGuiTabItemFlags_NoCloseButton;

    ImGuiTabItem* tab = TabBarFindTabByID(bar, id);
    const bool is_new = tab == NULL;
    if (is_new)
    {
        bar->Tabs.push_back(ImGuiTabItem());
        tab = &bar->Tabs.back();
        tab->ID = id;
        bar->TabsAddedNew = true;
    }
    bar->LastTabItemIdx = bar->Tabs.index_from_ptr(tab);

    ImVec2 size = TabItemCalcSize(label, p_open != NULL || (flags & ImGuiTabItemFlags_UnsavedDocument));
    tab->RequestedWidth = -1.0f;
    if (g.NextItemData.HasWidth)
        size.x = tab->RequestedWidth = g.NextItemData.Width;
    if (is_new)
        tab->Width = ImMax(1.0f, size.x);
    tab->ContentWidth = size.x;
    tab->BeginOrder = (short)Own(bar)->TabsActive++;

    const bool bar_appearing = bar->PrevFrameVisible + 1 < g.FrameCount;
    const bool appearing = tab->LastFrameVisible + 1 < g.FrameCount;
    const bool focused = (bar->Flags & ImGuiTabBarFlags_IsFocused) != 0;
    const bool just_unsaved = (flags & ImGuiTabItemFlags_UnsavedDocument) && !(tab->Flags & ImGuiTabItemFlags_UnsavedDocument);
    const bool is_button = (flags & ImGuiTabItemFlags_Button) != 0;
    tab->LastFrameVisible = g.FrameCount;
    tab->Flags = flags;
    tab->Window = docked;
    tab->NameOffset = -1;
    if (docked == NULL)
    {
        const int at = bar->TabsNames.Size, length = (int)strlen(label) + 1;
        bar->TabsNames.resize(at + length);
        memcpy(bar->TabsNames.Data + at, label, (size_t)length);
        tab->NameOffset = at;
    }

    if (!is_button)
    {
        if (appearing && (bar->Flags & ImGuiTabBarFlags_AutoSelectNewTabs) && bar->NextSelectedTabId == 0 && (!bar_appearing || bar->SelectedTabId == 0))
            bar->NextSelectedTabId = id;
        if ((flags & ImGuiTabItemFlags_SetSelected) && bar->SelectedTabId != id)
            bar->NextSelectedTabId = id;
    }
    bool visible = bar->VisibleTabId == id;
    if (visible)
        bar->VisibleTabWasSubmitted = true;
    // the first tab shows at once, in the bar's first frame
    if (!visible && bar->SelectedTabId == 0 && bar_appearing && docked == NULL && bar->Tabs.Size == 1 && !(bar->Flags & ImGuiTabBarFlags_AutoSelectNewTabs))
        visible = true;
    // it has no place yet
    if (appearing && (!bar_appearing || is_new))
    {
        ItemAdd(ImRect(), id, NULL, ImGuiItemFlags_NoNav);
        return !is_button && visible;
    }
    if (bar->SelectedTabId == id)
        tab->LastFrameSelected = g.FrameCount;

    const ImVec2 old_pos = window->DC.CursorPos;
    const bool middle = IsMiddle(*tab);
    size.x = tab->Width;
    const ImVec2 pos = bar->BarRect.Min + ImVec2(middle ? IM_TRUNC(tab->Offset - bar->ScrollAnim) : tab->Offset, 0.0f);
    const ImRect bb(pos, pos + size);
    const float clip_x1 = Own(bar)->ScrollMinX, clip_x2 = Own(bar)->ScrollMaxX;
    const bool clip = middle && (bb.Min.x < clip_x1 || bb.Max.x > clip_x2);
    if (clip)
        PushClipRect(ImVec2(ImMax(bb.Min.x, clip_x1), bb.Min.y - 1), ImVec2(clip_x2, bb.Max.y), true);
    const ImVec2 old_max = window->DC.CursorMaxPos;
    window->DC.CursorPos = pos;
    ItemSize(bb.GetSize(), style.FramePadding.y);
    window->DC.CursorMaxPos = old_max;
    if (!ItemAdd(bb, id))
    {
        if (clip)
            PopClipRect();
        window->DC.CursorPos = old_pos;
        return visible;
    }

    ImGuiButtonFlags button = (is_button ? ImGuiButtonFlags_PressedOnClickRelease : ImGuiButtonFlags_PressedOnClick) | ImGuiButtonFlags_AllowOverlap;
    if (g.DragDropActive && !g.DragDropPayload.IsDataType("_IMWINDOW"))
        button |= ImGuiButtonFlags_PressedOnDragDropHold;
    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held, button);
    if (pressed && !is_button)
        bar->NextSelectedTabId = id;
    // the bar is in the host's window, the tab is of its own
    if (held && docked && g.ActiveId == id && g.ActiveIdIsJustActivated)
        g.ActiveIdWindow = docked;

    // a floating window's only tab moves the window
    ImGuiDockNode* node = docked ? docked->DockNode : NULL;
    if (held && node && node->IsFloatingNode() && node->Windows.Size == 1 && IsMouseDragging(0, 0.0f))
        StartMouseMovingWindow(docked);
    else if (held && !appearing && IsMouseDragging(0))
        DragTab(bar, tab, bb, docked);

    ImDrawList* list = window->DrawList;
    const ImGuiCol col = (held || hovered) ? ImGuiCol_TabHovered : visible ? (focused ? ImGuiCol_TabSelected : ImGuiCol_TabDimmedSelected) : (focused ? ImGuiCol_Tab : ImGuiCol_TabDimmed);
    TabItemBackground(list, bb, flags, GetColorU32(col));
    if (visible && (bar->Flags & ImGuiTabBarFlags_DrawSelectedOverline) && style.TabBarOverlineSize > 0.0f)
    {
        // begins where the corner's curve ends
        const float scale = g.MainViewport.DpiScale;
        float x = IM_TRUNC(0.4f * style.TabRounding);
        if (x < 2.0f * scale)
            x = 0.0f;
        list->AddLine(bb.GetTL() + ImVec2(x, scale), bb.GetTR() + ImVec2(-x, scale), GetColorU32(focused ? ImGuiCol_TabSelectedOverline : ImGuiCol_TabDimmedSelectedOverline), style.TabBarOverlineSize);
    }
    RenderNavCursor(bb, id);

    // the right button selects too, for a menu of the tab
    if (bar->SelectedTabId != id && !is_button && IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup) && (IsMouseClicked(1) || IsMouseReleased(1)))
        bar->NextSelectedTabId = id;
    if (bar->Flags & ImGuiTabBarFlags_NoCloseWithMiddleMouseButton)
        flags |= ImGuiTabItemFlags_NoCloseWithMiddleMouseButton;

    const ImGuiID close_id = p_open ? ImHashStr("#CLOSE", 0, docked ? docked->ID : id) : 0;
    bool closed, clipped;
    TabItemLabel(list, bb, just_unsaved ? (flags & ~ImGuiTabItemFlags_UnsavedDocument) : flags, bar->FramePadding, label, id, close_id, visible, &closed, &clipped);
    if (closed && p_open)
    {
        *p_open = false;
        TabBarCloseTab(bar, tab);
    }
    if (docked && (hovered || g.HoveredId == close_id))
        g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_HoveredWindow;
    if (clip)
        PopClipRect();
    window->DC.CursorPos = old_pos;

    // the whole name when it does not fit
    if (clipped && g.HoveredId == id && !held && !(bar->Flags & ImGuiTabBarFlags_NoTooltip) && !(tab->Flags & ImGuiTabItemFlags_NoTooltip) && IsItemHovered(ImGuiHoveredFlags_ForTooltip))
        SetTooltip("%.*s", (int)(FindRenderedTextEnd(label) - label), label);
    GTestInfo(id, label);
    return is_button ? pressed : visible;
}

void ImGui::TabItemBackground(ImDrawList* list, const ImRect& bb, ImGuiTabItemFlags flags, ImU32 col)
{
    const ImGuiStyle& style = GImGui->Style;
    const float y1 = bb.Min.y + 1.0f, y2 = bb.Max.y - style.TabBarBorderSize;
    if (GSoftWidgets)
    {
        // a pill
        const ImVec2 a(bb.Min.x + 1.0f, y1 + 1.0f), b(bb.Max.x - 1.0f, y2 - 1.0f);
        if (b.x > a.x && b.y > a.y)
            list->AddRectFilled(a, b, col, (b.y - a.y) * 0.5f);
        return;
    }
    // round above, open below
    const float r = ImMax(0.0f, ImMin((flags & ImGuiTabItemFlags_Button) ? style.FrameRounding : style.TabRounding, bb.GetWidth() * 0.5f - 1.0f));
    const auto path = [&](float in)
    {
        list->PathLineTo(ImVec2(bb.Min.x + in, y2));
        list->PathArcToFast(ImVec2(bb.Min.x + r + in, y1 + r + in), r, 6, 9);
        list->PathArcToFast(ImVec2(bb.Max.x - r - in, y1 + r + in), r, 9, 12);
        list->PathLineTo(ImVec2(bb.Max.x - in, y2));
    };
    path(0.0f);
    list->PathFillConvex(col);
    if (style.TabBorderSize > 0.0f)
    {
        path(0.5f);
        list->PathStroke(GetColorU32(ImGuiCol_Border), 0, style.TabBorderSize);
    }
}

// name, and at the end the close button while the mouse is on the tab, or a dot when it is not saved
void ImGui::TabItemLabel(ImDrawList* list, const ImRect& bb, ImGuiTabItemFlags flags, ImVec2 padding, const char* label, ImGuiID tab_id, ImGuiID close_id, bool visible, bool* closed, bool* clipped)
{
    ImGuiContext& g = *GImGui;
    if (closed)  *closed = false;
    if (clipped) *clipped = false;
    if (bb.GetWidth() <= 1.0f)
        return;
    const ImVec2 text = CalcTextSize(label, NULL, true);
    const ImVec2 min = bb.Min + padding;
    float max_x = bb.Max.x - padding.x, clip_x = max_x;    // clip_x: letters may be cut here
    if (clipped)
        *clipped = min.x + text.x > clip_x;

    const float size = g.FontSize;
    const ImVec2 at(ImMax(bb.Min.x, bb.Max.x - padding.x - size), min.y);
    const bool mouse_on = g.HoveredId == tab_id || g.HoveredId == close_id || g.ActiveId == tab_id || g.ActiveId == close_id;
    const bool close = close_id != 0 && mouse_on && (visible || bb.GetWidth() >= ImMax(size, g.Style.TabMinWidthForCloseButton));
    const bool mark = (flags & ImGuiTabItemFlags_UnsavedDocument) && at.x + size <= bb.Max.x;
    if (close)
    {
        const ImGuiLastItemData last = g.LastItemData;
        const bool pressed = CloseButton(close_id, at);
        g.LastItemData = last;
        if (closed)
            *closed = pressed || (!(flags & ImGuiTabItemFlags_NoCloseWithMiddleMouseButton) && IsMouseClicked(2));
    }
    else if (mark)
        RenderBullet(list, at + ImVec2(size, size) * 0.5f, GetColorU32(ImGuiCol_Text));

    float ellipsis_x = close ? clip_x : bb.Max.x - 1.0f;
    if (close || mark)
    {
        clip_x -= close ? size : size * 0.80f;
        max_x -= mark ? size * 0.80f : 0.0f;
        ellipsis_x = clip_x;
    }
    PushTextOutlineOff();
    RenderTextEllipsis(list, min, ImVec2(max_x, bb.Max.y), clip_x, ellipsis_x, label, NULL, &text);
    PopTextOutlineOff();
}

// Tables, the older columns, and long lists of which only a part is seen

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

static const float BorderSize = 1.0f;
static const float ResizeHalfWidth = 4.0f;        // the mouse takes a border from this far
static const float ResizeHoverTime = 0.06f;       // before a border under the mouse is shown
static const ImU32 NoColor = IM_COL32(0, 0, 0, 1);

namespace ImGui { ImGuiTable* TableOfWindow(ImGuiWindow* window); void ColumnsForget(ImGuiWindow* window); }

//------------------------------------------------------- tables

struct TableColumn
{
    ImGuiTableColumnFlags Flags = 0;
    ImGuiID UserID = 0;
    float   WidthRequest = -1.0f, WidthGiven = 0.0f, WidthMax = 0.0f, WidthAuto = 0.0f;
    float   StretchWeight = -1.0f, InitWidthOrWeight = 0.0f;
    float   MinX = 0.0f, MaxX = 0.0f, WorkMinX = 0.0f, WorkMaxX = 0.0f, ItemWidth = 0.0f;
    ImRect  ClipRect;
    float   ContentMaxX = 0.0f, HeaderMaxX = 0.0f, HeaderIdealMaxX = 0.0f;   // how far right something was drawn
    int     NameOffset = -1, DisplayOrder = -1, PlaceAmongEnabled = -1, Prev = -1, Next = -1;
    int     SortOrder = -1, Channel = 0;
    ImU8    SortDirection = ImGuiSortDirection_None, SortCount = 0, SortMask = 0, SortList = 0;    // the directions a click goes through
    ImU8    AutoFitFrames = 0, KeepDrawingFrames = 0;     // a bit for each frame still to come
    bool    Enabled = false, UserEnabled = true, UserEnabledNext = true, Visible = false, SkipItems = false, WantsItems = false;
    bool    KeepWidthAuto = false;
};

struct ImGuiTable
{
    struct CellColor { ImU32 Color; int Column; };
    struct Instance { ImGuiID ID; float OuterHeight, HeaderHeight; };   // the same table can be drawn in many places

    ImGuiID          ID = 0;
    ImGuiTableFlags  Flags = 0, LoadedFlags = 0;           // LoadedFlags: what the settings file knew of
    ImVector<TableColumn> Columns;
    ImVector<int>    Order;                                // left to right
    ImVector<char>   Names;
    ImVector<CellColor> CellColors;                        // of this row
    ImVector<Instance> Instances;
    int              InstanceNow = 0, InstanceUsed = -1;   // InstanceUsed: the one the mouse did something in
    int              LastFrameActive = -1, DeclaredCount = 0;
    int              EnabledCount = 0, EnabledFixedCount = 0, FirstEnabled = -1, LastEnabled = -1, FirstStretched = -1, LastStretched = -1;
    int              CurrentRow = -1, CurrentColumn = -1, RowColorCounter = 0;
    ImGuiTableRowFlags RowFlags = 0, LastRowFlags = 0;
    ImU32            RowColor[2] = {}, BorderStrong = 0, BorderLight = 0;
    float            RowY1 = 0.0f, RowY2 = 0.0f, RowMinHeight = 0.0f, RowPaddingY = 0.0f, RowBaseline = 0.0f, RowIndent = 0.0f;
    float            OuterPaddingX = 0.0f, CellPaddingX = 0.0f, SpacingX1 = 0.0f, SpacingX2 = 0.0f;
    float            HostIndent = 0.0f, MinColumnWidth = 0.0f, InnerWidth = 0.0f, AutoFitWidth = 0.0f, StretchSum = 0.0f, RefScale = 0.0f;
    float            BorderX1 = 0.0f, BorderX2 = 0.0f, ResizeKeepX2 = 0.0f, ResizedNextWidth = FLT_MAX;
    ImRect           OuterRect, InnerRect, WorkRect, InnerClipRect, BgClipRect, HostClipRect, ClipBeforeBackground, OuterClipRect;
    ImGuiWindow*     Outer = NULL;
    ImGuiWindow*     Inner = NULL;                         // itself, or a scrolling window in it
    ImDrawListSplitter Splitter;                           // the background, over it what spans all columns, then each column
    int              HoveredBody = -1, HoveredBorder = -1, Highlighted = -1;
    int              Resized = -1, LastResized = -1, AutoFitOne = -1;
    int              HeldHeader = -1, Reordered = -1, ReorderDir = 0, MenuColumn = -1;
    bool             IsLayoutLocked = false, IsInsideRow = false, IsInitializing = false, IsSortDirty = false, IsUsingHeaders = false;
    bool             IsMenuOpen = false, IsSettingsWanted = false, IsSettingsDirty = false, IsDefaultOrder = true, IsResetOrderWanted = false;
    bool             IsActiveIdInTable = false, WasActiveIdAlive = false, ScrollbarYPrev = false, ScrollbarY = false, HostSkipItems = false;
    bool             IsDefaultSizing = false;

    // put back at the end
    ImVec2           UserOuterSize;
    ImRect           OldWorkRect, OldParentWorkRect;
    ImVec2           OldPrevLineSize, OldCurrLineSize, OldCursorMaxPos;
    float            OldColumnsOffset = 0.0f, OldItemWidth = 0.0f;
    int              OldItemWidthStackSize = 0;

    Instance& instance() { return Instances[InstanceNow]; }
    const char* name(int n) const { return Columns[n].NameOffset < 0 ? "" : &Names[Columns[n].NameOffset]; }
};
typedef ImGuiTable Table;

static ImGuiStorage TablesById;

//--- the settings file

struct SavedColumn { float WidthOrWeight = 0.0f; ImGuiID UserID = 0; int Order = -1, SortOrder = -1; ImU8 SortDirection = 0; bool Enabled = true, Stretch = false; };
struct SavedTable { ImGuiID ID = 0; ImGuiTableFlags Flags = 0; float RefScale = 0.0f; ImVector<SavedColumn> Columns; };
static ImVector<SavedTable*> SavedTables;

static SavedTable* find_saved(ImGuiID id)
{
    for (SavedTable* t : SavedTables)
        if (t->ID == id)
            return t;
    return NULL;
}
static SavedTable* make_saved(ImGuiID id, int columns)
{
    SavedTable* t = find_saved(id);
    if (!t)
        SavedTables.push_back(t = IM_NEW<SavedTable>());
    t->ID = id;
    t->Flags = 0;
    t->RefScale = 0.0f;
    t->Columns.resize(0);
    t->Columns.resize(columns, SavedColumn());
    for (int i = 0; i < columns; i++)
        t->Columns[i].Order = i;
    return t;
}

static void settings_clear() { SavedTables.clear_delete(); }

static void* settings_open(const char* name)
{
    ImGuiID id = 0;
    int columns = 0;
    if (sscanf(name, "0x%08X,%d", &id, &columns) < 2 || columns <= 0 || columns > 512)
        return NULL;
    return make_saved(id, columns);
}

static void settings_line(void* entry, const char* line)
{
    SavedTable* t = (SavedTable*)entry;
    float f = 0.0f;
    int n = 0, r = 0;
    char c = 0;
    if (sscanf(line, "RefScale=%f", &f) == 1)
    {
        t->RefScale = f;
        return;
    }
    if (sscanf(line, "Column %d%n", &n, &r) != 1 || n < 0 || n >= t->Columns.Size)
        return;
    SavedColumn& col = t->Columns[n];
    auto go_on = [&] { line += r; while (*line == ' ' || *line == '\t') line++; };
    go_on();
    unsigned int id = 0;
    if (sscanf(line, "UserID=%x%n", &id, &r) == 1)      { go_on(); col.UserID = id; }
    if (sscanf(line, "Width=%d%n", &n, &r) == 1)        { go_on(); col.WidthOrWeight = (float)n; col.Stretch = false; t->Flags |= ImGuiTableFlags_Resizable; }
    if (sscanf(line, "Weight=%f%n", &f, &r) == 1)       { go_on(); col.WidthOrWeight = f; col.Stretch = true; t->Flags |= ImGuiTableFlags_Resizable; }
    if (sscanf(line, "Visible=%d%n", &n, &r) == 1)      { go_on(); col.Enabled = n != 0; t->Flags |= ImGuiTableFlags_Hideable; }
    if (sscanf(line, "Order=%d%n", &n, &r) == 1)        { go_on(); col.Order = n; t->Flags |= ImGuiTableFlags_Reorderable; }
    if (sscanf(line, "Sort=%d%c%n", &n, &c, &r) == 2)   { col.SortOrder = n; col.SortDirection = c == '^' ? ImGuiSortDirection_Descending : ImGuiSortDirection_Ascending; t->Flags |= ImGuiTableFlags_Sortable; }
}

static void settings_write(ImVector<char>* out)
{
    using ImGui::AppendF;
    for (SavedTable* t : SavedTables)
    {
        const bool size = (t->Flags & ImGuiTableFlags_Resizable) != 0, visible = (t->Flags & ImGuiTableFlags_Hideable) != 0;
        const bool order = (t->Flags & ImGuiTableFlags_Reorderable) != 0, sort = (t->Flags & ImGuiTableFlags_Sortable) != 0;
        if (!size && !visible && !order && !sort)
            continue;
        AppendF(out, "[Table][0x%08X,%d]\n", t->ID, t->Columns.Size);
        if (t->RefScale != 0.0f)
            AppendF(out, "RefScale=%g\n", t->RefScale);
        for (int i = 0; i < t->Columns.Size; i++)
        {
            const SavedColumn& c = t->Columns[i];
            const bool sorted = sort && c.SortOrder != -1;
            if (c.UserID == 0 && !size && !visible && !order && !sorted)
                continue;
            AppendF(out, "Column %-2d", i);
            if (c.UserID != 0)      AppendF(out, " UserID=%08X", c.UserID);
            if (size && c.Stretch)  AppendF(out, " Weight=%.4f", c.WidthOrWeight);
            if (size && !c.Stretch) AppendF(out, " Width=%d", (int)c.WidthOrWeight);
            if (visible)            AppendF(out, " Visible=%d", c.Enabled ? 1 : 0);
            if (order)              AppendF(out, " Order=%d", c.Order);
            if (sorted)             AppendF(out, " Sort=%d%c", c.SortOrder, c.SortDirection == ImGuiSortDirection_Ascending ? 'v' : '^');
            AppendF(out, "\n");
        }
        AppendF(out, "\n");
    }
}

static void settings_apply()
{
    for (Table* t : GImGui->Tables)
        t->IsSettingsWanted = true;
}

static void load_settings(Table* t)
{
    t->IsSettingsWanted = false;
    SavedTable* saved = (t->Flags & ImGuiTableFlags_NoSavedSettings) ? NULL : find_saved(t->ID);
    if (!saved)
        return;
    const int count = t->Columns.Size;
    if (saved->Columns.Size != count)
        t->IsSettingsDirty = true;
    t->LoadedFlags = saved->Flags;
    t->RefScale = saved->RefScale;
    for (int i = 0; i < count && i < saved->Columns.Size; i++)
    {
        const SavedColumn& from = saved->Columns[i];
        TableColumn& c = t->Columns[i];
        if (saved->Flags & ImGuiTableFlags_Resizable)
        {
            (from.Stretch ? c.StretchWeight : c.WidthRequest) = from.WidthOrWeight;
            c.AutoFitFrames = 0;
        }
        c.DisplayOrder = (saved->Flags & ImGuiTableFlags_Reorderable) ? from.Order : i;
        c.UserEnabled = c.UserEnabledNext = from.Enabled;
        c.SortOrder = from.SortOrder;
        c.SortDirection = from.SortDirection;
    }
    // each place once, or none of it is believed
    for (int& o : t->Order)
        o = -1;
    bool good = true;
    for (int i = 0; i < count && good; i++)
    {
        const int o = t->Columns[i].DisplayOrder;
        good = o >= 0 && o < count && t->Order[o] == -1;
        if (good)
            t->Order[o] = i;
    }
    for (int i = 0; i < count && !good; i++)
        t->Order[i] = t->Columns[i].DisplayOrder = i;
}

static void save_settings(Table* t)
{
    t->IsSettingsDirty = false;
    if (t->Flags & ImGuiTableFlags_NoSavedSettings)
        return;
    SavedTable* saved = make_saved(t->ID, t->Columns.Size);
    for (int i = 0; i < t->Columns.Size; i++)
    {
        const TableColumn& c = t->Columns[i];
        SavedColumn& to = saved->Columns[i];
        to.Stretch = (c.Flags & ImGuiTableColumnFlags_WidthStretch) != 0;
        to.WidthOrWeight = to.Stretch ? c.StretchWeight : c.WidthRequest;
        to.Order = c.DisplayOrder;
        to.SortOrder = c.SortOrder;
        to.SortDirection = c.SortDirection;
        to.Enabled = c.UserEnabled;
        if (!to.Stretch)
            saved->RefScale = t->RefScale;
        // only what differs from the program's own is worth a line
        if (to.WidthOrWeight != c.InitWidthOrWeight)
            saved->Flags |= ImGuiTableFlags_Resizable;
        if (c.DisplayOrder != i)
            saved->Flags |= ImGuiTableFlags_Reorderable;
        if (c.SortOrder != -1)
            saved->Flags |= ImGuiTableFlags_Sortable;
        if (c.UserEnabled != ((c.Flags & ImGuiTableColumnFlags_DefaultHide) == 0))
            saved->Flags |= ImGuiTableFlags_Hideable;
    }
    saved->Flags &= t->Flags;
    ImGui::MarkIniSettingsDirty();
}

void ImGui::TableStartup()
{
    AddSettingsPart({ "Table", settings_clear, settings_open, settings_line, settings_write, settings_apply });
}

void ImGui::TableShutdown()
{
    ImGuiContext& g = *GImGui;
    for (ImGuiWindow* w : g.Windows)
        ColumnsForget(w);
    g.Tables.clear_delete();
    g.TableStack.clear();
    g.CurrentTable = NULL;
    TablesById.Clear();
    settings_clear();
}

void ImGui::TableNewFrame()
{
    // the lists of a table not drawn for a while
    ImGuiContext& g = *GImGui;
    if (g.FrameCount % 600 == 0)
        for (Table* t : g.Tables)
            if (t->LastFrameActive + 600 < g.FrameCount && t->Splitter._Channels.Size > 0)
                t->Splitter.ClearFreeMemory();
}

// the table a window is in the middle of
ImGuiTable* ImGui::TableOfWindow(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    for (int i = g.TableStack.Size - 1; i >= 0 && window; i--)
        if (g.TableStack[i]->Outer == window || g.TableStack[i]->Inner == window)
            return g.TableStack[i];
    return NULL;
}

//--- sorting

static ImU8 sort_direction(const TableColumn& c, int n) { return (c.SortList >> (n * 2)) & 3; }

static void fix_sort_direction(Table* t, TableColumn& c)
{
    if (c.SortOrder == -1 || (c.SortMask & (1 << c.SortDirection)))
        return;
    c.SortDirection = sort_direction(c, 0);
    t->IsSortDirty = true;
}

// orders are 0, 1, 2.. without holes, only one column without SortMulti, at least one without SortTristate
static void clean_sorting(Table* t)
{
    t->IsSortDirty = false;
    int count = 0;
    for (TableColumn& c : t->Columns)
        if (!c.Enabled)
            c.SortOrder = -1;
    // the lowest one left each time: two can have the same order
    ImVector<int> was;
    for (TableColumn& c : t->Columns)
    {
        was.push_back(c.SortOrder);
        c.SortOrder = -1;
    }
    const int most = (t->Flags & ImGuiTableFlags_SortMulti) ? t->Columns.Size : 1;
    while (count < most)
    {
        int best = -1;
        for (int i = 0; i < was.Size; i++)
            if (was[i] != -1 && (best == -1 || was[i] < was[best]))
                best = i;
        if (best == -1)
            break;
        t->Columns[best].SortOrder = count++;
        was[best] = -1;
    }
    if (count == 0 && !(t->Flags & ImGuiTableFlags_SortTristate))
        for (TableColumn& c : t->Columns)
            if (c.Enabled && !(c.Flags & ImGuiTableColumnFlags_NoSort))
            {
                c.SortOrder = 0;
                c.SortDirection = sort_direction(c, 0);
                break;
            }
}

static void sort_clicked(Table* t, int column, bool append)
{
    TableColumn& c = t->Columns[column];
    ImU8 dir = sort_direction(c, 0);
    if (c.SortOrder != -1)
        for (int n = 0; n < c.SortCount; n++)
            if (c.SortDirection == sort_direction(c, n))
            {
                dir = sort_direction(c, (n + 1) % c.SortCount);
                break;
            }

    append = append && (t->Flags & ImGuiTableFlags_SortMulti);
    int last = 0;
    if (append)
        for (const TableColumn& o : t->Columns)
            last = ImMax(last, o.SortOrder);
    c.SortDirection = dir;
    if (dir == ImGuiSortDirection_None)
        c.SortOrder = -1;
    else if (c.SortOrder == -1 || !append)
        c.SortOrder = append ? last + 1 : 0;
    for (TableColumn& o : t->Columns)
    {
        if (&o != &c && !append)
            o.SortOrder = -1;
        fix_sort_direction(t, o);
    }
    t->IsSettingsDirty = t->IsSortDirty = true;
}

//--- widths

static float width_auto(const Table* t, const TableColumn& c)
{
    float w = c.ContentMaxX - c.WorkMinX;
    if (!(c.Flags & ImGuiTableColumnFlags_NoHeaderWidth))
        w = ImMax(w, c.HeaderIdealMaxX - c.WorkMinX);
    // one that cannot be resized keeps what the program asked for
    if ((c.Flags & ImGuiTableColumnFlags_WidthFixed) && c.InitWidthOrWeight > 0.0f)
        if (!(t->Flags & ImGuiTableFlags_Resizable) || (c.Flags & ImGuiTableColumnFlags_NoResize))
            w = c.InitWidthOrWeight;
    return ImMax(w, t->MinColumnWidth);
}

// the columns right of it stay in the table
static float width_max(const Table* t, const TableColumn& c)
{
    if (t->Flags & (ImGuiTableFlags_ScrollX | ImGuiTableFlags_NoKeepColumnsVisible))
        return FLT_MAX;
    const float least = t->MinColumnWidth + t->CellPaddingX * 2.0f + t->SpacingX1 + t->SpacingX2;
    return t->WorkRect.Max.x - (t->EnabledCount - c.PlaceAmongEnabled - 1) * least - c.MinX - t->SpacingX2 - t->CellPaddingX * 2.0f - t->OuterPaddingX;
}

static void set_width(Table* t, int column, float width)
{
    TableColumn& c = t->Columns[column];
    width = ImClamp(width, t->MinColumnWidth, ImMax(t->MinColumnWidth, c.WidthMax));
    if (c.WidthGiven == width || c.WidthRequest == width)
        return;

    // a fixed column moves all after it, unless a stretched one before it would take that back
    int other = c.Next;
    if ((c.Flags & ImGuiTableColumnFlags_WidthFixed) && (other == -1 || t->FirstStretched == -1 || t->Columns[t->FirstStretched].DisplayOrder >= c.DisplayOrder))
    {
        c.WidthRequest = width;
        t->IsSettingsDirty = true;
        return;
    }
    // else its neighbour gives the room
    if (other == -1)
        other = c.Prev;
    if (other == -1)
        return;
    TableColumn& o = t->Columns[other];
    const float o_width = ImMax(o.WidthRequest - (width - c.WidthRequest), t->MinColumnWidth);
    c.WidthRequest = c.WidthRequest + o.WidthRequest - o_width;
    o.WidthRequest = o_width;
    if ((c.Flags | o.Flags) & ImGuiTableColumnFlags_WidthStretch)
    {
        float weights = 0.0f, widths = 0.0f;
        for (int pass = 0; pass < 2; pass++)
            for (TableColumn& s : t->Columns)
                if (s.Enabled && (s.Flags & ImGuiTableColumnFlags_WidthStretch))
                {
                    if (pass == 0)
                        weights += s.StretchWeight, widths += s.WidthRequest;
                    else
                        s.StretchWeight = s.WidthRequest / widths * weights;
                }
    }
    t->IsSettingsDirty = true;
}

static void fit_one(Table* t, int column)
{
    if (!t->Columns[column].Enabled)
        return;
    t->Columns[column].KeepDrawingFrames = 1;
    t->AutoFitOne = column;
}

static void fit_all(Table* t)
{
    for (TableColumn& c : t->Columns)
        if (c.Enabled || (c.Flags & ImGuiTableColumnFlags_WidthStretch))
        {
            c.KeepDrawingFrames = 1;
            c.AutoFitFrames = 1 << 1;
        }
}

static void set_column_flags(Table* t, TableColumn& c, ImGuiTableColumnFlags flags)
{
    if (!(flags & ImGuiTableColumnFlags_WidthMask_))
    {
        const int sizing = t->Flags & ImGuiTableFlags_SizingMask_;
        const bool fixed = sizing == ImGuiTableFlags_SizingFixedFit || sizing == ImGuiTableFlags_SizingFixedSame;
        flags |= fixed ? ImGuiTableColumnFlags_WidthFixed : ImGuiTableColumnFlags_WidthStretch;
    }
    if (!(t->Flags & ImGuiTableFlags_Resizable))
        flags |= ImGuiTableColumnFlags_NoResize;
    const int no_sort = ImGuiTableColumnFlags_NoSortAscending | ImGuiTableColumnFlags_NoSortDescending;
    if ((flags & no_sort) == no_sort)
        flags |= ImGuiTableColumnFlags_NoSort;
    if (!(flags & ImGuiTableColumnFlags_IndentMask_))
        flags |= t->Columns.index_from_ptr(&c) == 0 ? ImGuiTableColumnFlags_IndentEnable : ImGuiTableColumnFlags_IndentDisable;
    c.Flags = flags | (c.Flags & ImGuiTableColumnFlags_StatusMask_);

    c.SortCount = c.SortMask = c.SortList = 0;
    if (!(t->Flags & ImGuiTableFlags_Sortable))
        return;
    auto add = [&](ImU8 dir) { c.SortMask |= 1 << dir; c.SortList |= dir << (c.SortCount * 2); c.SortCount++; };
    const bool up = !(flags & ImGuiTableColumnFlags_NoSortAscending), down = !(flags & ImGuiTableColumnFlags_NoSortDescending);
    const bool up_first = (flags & ImGuiTableColumnFlags_PreferSortAscending) != 0, down_first = (flags & ImGuiTableColumnFlags_PreferSortDescending) != 0;
    if (up && up_first)      add(ImGuiSortDirection_Ascending);
    if (down && down_first)  add(ImGuiSortDirection_Descending);
    if (up && !up_first)     add(ImGuiSortDirection_Ascending);
    if (down && !down_first) add(ImGuiSortDirection_Descending);
    if ((t->Flags & ImGuiTableFlags_SortTristate) || c.SortCount == 0)
        add(ImGuiSortDirection_None);
    fix_sort_direction(t, c);
}

//--- begin

// what was dragged in the last frame
static void apply_requests(Table* t)
{
    if (t->InstanceNow == 0)
    {
        if (t->Resized != -1 && t->ResizedNextWidth != FLT_MAX)
            set_width(t, t->Resized, t->ResizedNextWidth);
        t->LastResized = t->Resized;
        t->ResizedNextWidth = FLT_MAX;
        t->Resized = -1;
        if (t->AutoFitOne != -1)
            set_width(t, t->AutoFitOne, t->Columns[t->AutoFitOne].WidthAuto);
        t->AutoFitOne = -1;

        if (t->HeldHeader == -1)
            t->Reordered = -1;
        t->HeldHeader = -1;
        if (t->Reordered != -1 && t->ReorderDir != 0)
        {
            const TableColumn& c = t->Columns[t->Reordered];
            const int other = t->ReorderDir < 0 ? c.Prev : c.Next;
            const int to = other == -1 ? c.DisplayOrder : t->Columns[other].DisplayOrder;
            for (int o = c.DisplayOrder; o != to; o += t->ReorderDir)
                t->Order[o] = t->Order[o + t->ReorderDir];
            t->Order[to] = t->Reordered;
            for (int o = 0; o < t->Order.Size; o++)
                t->Columns[t->Order[o]].DisplayOrder = o;
            t->ReorderDir = 0;
            t->IsSettingsDirty = true;
        }
    }
    if (t->IsResetOrderWanted)
    {
        for (int i = 0; i < t->Order.Size; i++)
            t->Order[i] = t->Columns[i].DisplayOrder = i;
        t->IsResetOrderWanted = false;
        t->IsSettingsDirty = true;
    }
}

bool ImGui::BeginTable(const char* str_id, int columns, ImGuiTableFlags flags, const ImVec2& outer_size, float inner_width)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* outer = GetCurrentWindow();
    const ImGuiID id = outer->GetID(str_id);
    if (outer->SkipItems || columns <= 0)
        return false;

    const bool scrolls = (flags & (ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY)) != 0;
    const ImVec2 avail = GetContentRegionAvail();
    const ImVec2 size = ImTrunc(CalcItemSize(outer_size, ImMax(avail.x, 1.0f), scrolls ? ImMax(avail.y, 1.0f) : 0.0f));
    const ImRect outer_rect(outer->DC.CursorPos, outer->DC.CursorPos + size);
    const bool is_measured = outer->AutoFitFramesX > 0 || outer->AutoFitFramesY > 0;
    if (scrolls && IsClippedEx(outer_rect, 0) && !is_measured)
    {
        ItemSize(outer_rect);
        ItemAdd(outer_rect, id);
        return false;
    }

    Table* t = (Table*)TablesById.GetVoidPtr(id);
    if (!t)
    {
        t = IM_NEW<Table>();
        t->ID = id;
        g.Tables.push_back(t);
        TablesById.SetVoidPtr(id, t);
    }

    //--- flags that follow from others
    t->IsDefaultSizing = (flags & ImGuiTableFlags_SizingMask_) == 0;
    if (t->IsDefaultSizing)
        flags |= (flags & ImGuiTableFlags_ScrollX) || (outer->Flags & ImGuiWindowFlags_AlwaysAutoResize) ? ImGuiTableFlags_SizingFixedFit : ImGuiTableFlags_SizingStretchSame;
    if ((flags & ImGuiTableFlags_SizingMask_) == ImGuiTableFlags_SizingFixedSame)
        flags |= ImGuiTableFlags_NoKeepColumnsVisible;
    if (flags & ImGuiTableFlags_Resizable)
        flags |= ImGuiTableFlags_BordersInnerV;
    if (scrolls)
        flags &= ~(ImGuiTableFlags_NoHostExtendX | ImGuiTableFlags_NoHostExtendY);
    if (flags & ImGuiTableFlags_NoBordersInBodyUntilResize)
        flags &= ~ImGuiTableFlags_NoBordersInBody;
    if (!(flags & (ImGuiTableFlags_Resizable | ImGuiTableFlags_Hideable | ImGuiTableFlags_Reorderable | ImGuiTableFlags_Sortable)) || (outer->RootWindow->Flags & ImGuiWindowFlags_NoSavedSettings))
        flags |= ImGuiTableFlags_NoSavedSettings;

    const int last_frame = t->LastFrameActive;
    const ImGuiTableFlags last_flags = t->Flags;
    t->InstanceNow = last_frame == g.FrameCount ? t->InstanceNow + 1 : 0;
    t->Flags = flags;
    t->LastFrameActive = g.FrameCount;
    t->Outer = t->Inner = outer;
    t->IsLayoutLocked = t->IsInsideRow = false;
    t->InnerWidth = inner_width;
    t->UserOuterSize = outer_size;
    t->Splitter.Clear();
    if (t->Instances.Size <= t->InstanceNow)
        t->Instances.push_back({});
    ImGuiID instance_id = id;
    if (t->InstanceNow > 0)
    {
        const ImGuiID seed = ImHashStr("##Instances", 0, id);
        instance_id = ImHashData(&t->InstanceNow, sizeof(int), seed);
    }
    t->instance().ID = instance_id;

    //--- a scrolling one has a window
    if (scrolls)
    {
        const bool only_x = !(flags & ImGuiTableFlags_ScrollY);
        const float content_x = (flags & ImGuiTableFlags_ScrollX) && inner_width > 0.0f ? inner_width : 0.0f;
        if (only_x || content_x > 0.0f)
            SetNextWindowContentSize(ImVec2(content_x, only_x ? FLT_MIN : 0.0f));       // no bar down the side for a line too much
        if (!(last_flags & (ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY)) && !g.NextWindowData.HasScroll)
            SetNextWindowScroll(ImVec2(0.0f, 0.0f));
        BeginChildEx(str_id, instance_id, outer_rect.GetSize(), 0, (flags & ImGuiTableFlags_ScrollX) ? ImGuiWindowFlags_HorizontalScrollbar : 0);
        t->Inner = g.CurrentWindow;
        t->WorkRect = t->Inner->WorkRect;
        t->OuterRect = t->Inner->Rect();
        t->InnerRect = t->Inner->InnerRect;
        if (t->Inner->SkipItems && is_measured)
            t->Inner->SkipItems = false;
        if (t->InstanceNow == 0)
        {
            t->ScrollbarYPrev = t->ScrollbarY;
            t->ScrollbarY = false;
        }
        t->ScrollbarY |= t->Inner->ScrollbarY;
    }
    else
    {
        t->WorkRect = t->OuterRect = t->InnerRect = outer_rect;
        t->ScrollbarYPrev = t->ScrollbarY = false;
    }
    PushOverrideID(id);
    if (t->InstanceNow > 0)
        PushOverrideID(instance_id);

    ImGuiWindow* inner = t->Inner;
    t->HostIndent = inner->DC.Indent;
    t->HostClipRect = inner->ClipRect;
    t->HostSkipItems = inner->SkipItems;
    t->OldWorkRect = inner->WorkRect;
    t->OldParentWorkRect = inner->ParentWorkRect;
    t->OldColumnsOffset = outer->DC.ColumnsOffset;
    t->OldPrevLineSize = inner->DC.PrevLineSize;
    t->OldCurrLineSize = inner->DC.CurrLineSize;
    t->OldCursorMaxPos = inner->DC.CursorMaxPos;
    t->OldItemWidth = outer->DC.ItemWidth;
    t->OldItemWidthStackSize = outer->DC.ItemWidthStack.Size;
    inner->DC.PrevLineSize = inner->DC.CurrLineSize = ImVec2(0.0f, 0.0f);

    // what scrolls stays inside of the outer border
    if (inner != outer)
    {
        ImRect& r = t->HostClipRect;
        if (flags & ImGuiTableFlags_BordersOuterV)
        {
            r.Min.x = ImMin(r.Min.x + BorderSize, r.Max.x);
            if (inner->DecoRight == 0.0f)
                r.Max.x = ImMax(r.Max.x - BorderSize, r.Min.x);
        }
        if (flags & ImGuiTableFlags_BordersOuterH)
        {
            r.Min.y = ImMin(r.Min.y + BorderSize, r.Max.y);
            if (inner->DecoBottom == 0.0f)
                r.Max.y = ImMax(r.Max.y - BorderSize, r.Min.y);
        }
    }

    //--- padding: beside a border it is in the cell, without one between them
    const bool pad_outer = (flags & ImGuiTableFlags_NoPadOuterX) ? false : (flags & (ImGuiTableFlags_PadOuterX | ImGuiTableFlags_BordersOuterV)) != 0;
    const float pad_inner = (flags & ImGuiTableFlags_NoPadInnerX) ? 0.0f : g.Style.CellPadding.x;
    const bool inner_borders = (flags & ImGuiTableFlags_BordersInnerV) != 0;
    t->SpacingX2 = inner_borders ? 0.0f : pad_inner;
    t->SpacingX1 = t->SpacingX2 + (inner_borders ? BorderSize : 0.0f);
    t->CellPaddingX = inner_borders ? pad_inner : 0.0f;
    t->OuterPaddingX = ((flags & ImGuiTableFlags_BordersOuterV) ? BorderSize : 0.0f) + (pad_outer ? g.Style.CellPadding.x : 0.0f) - t->CellPaddingX;

    t->CurrentColumn = t->CurrentRow = -1;
    t->RowColorCounter = 0;
    t->RowFlags = t->LastRowFlags = 0;
    t->InnerClipRect = inner == outer ? t->WorkRect : inner->ClipRect;
    t->InnerClipRect.ClipWith(t->WorkRect);
    t->InnerClipRect.ClipWithFull(t->HostClipRect);
    t->InnerClipRect.Max.y = (flags & ImGuiTableFlags_NoHostExtendY) ? ImMin(t->InnerClipRect.Max.y, inner->WorkRect.Max.y) : t->HostClipRect.Max.y;
    t->RowY1 = t->RowY2 = t->WorkRect.Min.y;
    t->RowBaseline = t->RowPaddingY = 0.0f;
    t->DeclaredCount = 0;
    if (last_frame + 1 < g.FrameCount)
        t->IsActiveIdInTable = false;
    t->BorderStrong = GetColorU32(ImGuiCol_TableBorderStrong);
    t->BorderLight = GetColorU32(ImGuiCol_TableBorderLight);
    g.TableStack.push_back(t);
    g.CurrentTable = t;
    if ((last_flags & ImGuiTableFlags_Reorderable) && !(flags & ImGuiTableFlags_Reorderable))
        t->IsResetOrderWanted = true;

    //--- a new table, or another number of columns
    if (t->Columns.Size != columns)
    {
        const int had = t->Columns.Size;
        t->Columns.resize(columns, TableColumn());
        t->Order.resize(columns);
        for (int i = 0; i < columns; i++)
        {
            t->Order[i] = t->Columns[i].DisplayOrder = i;
            if (i >= had)
                t->Columns[i].KeepWidthAuto = true;
        }
        t->IsInitializing = t->IsSettingsWanted = t->IsSortDirty = true;
        t->InstanceUsed = t->MenuColumn = t->Reordered = t->Resized = t->LastResized = t->AutoFitOne = t->HoveredBody = t->HoveredBorder = -1;
    }
    if (t->IsSettingsWanted)
        load_settings(t);

    // widths follow the text size
    if (t->RefScale != 0.0f && t->RefScale != g.FontSize)
        for (TableColumn& c : t->Columns)
            c.WidthRequest *= g.FontSize / t->RefScale;
    t->RefScale = g.FontSize;

    inner->SkipItems = true;                     // until the first cell
    t->Names.resize(0);
    apply_requests(t);
    return true;
}

void ImGui::TableSetupColumn(const char* label, ImGuiTableColumnFlags flags, float init_width_or_weight, ImGuiID user_id)
{
    Table* t = GImGui->CurrentTable;
    if (!t || t->DeclaredCount >= t->Columns.Size)
        return;
    TableColumn& c = t->Columns[t->DeclaredCount++];

    const int sizing = t->Flags & ImGuiTableFlags_SizingMask_;
    if (!(flags & ImGuiTableColumnFlags_WidthMask_) && init_width_or_weight > 0.0f && (sizing == ImGuiTableFlags_SizingFixedFit || sizing == ImGuiTableFlags_SizingFixedSame))
        flags |= ImGuiTableColumnFlags_WidthFixed;
    if (flags & ImGuiTableColumnFlags_AngledHeader)
        flags |= ImGuiTableColumnFlags_NoHeaderLabel;
    set_column_flags(t, c, flags);
    c.UserID = user_id;
    c.InitWidthOrWeight = init_width_or_weight;

    if (t->IsInitializing)
    {
        if (c.WidthRequest < 0.0f && c.StretchWeight < 0.0f && init_width_or_weight > 0.0f)
        {
            ((c.Flags & ImGuiTableColumnFlags_WidthFixed) ? c.WidthRequest : c.StretchWeight) = init_width_or_weight;
            c.AutoFitFrames = 0;
        }
        if ((c.Flags & ImGuiTableColumnFlags_DefaultHide) && !(t->LoadedFlags & ImGuiTableFlags_Hideable))
            c.UserEnabled = c.UserEnabledNext = false;
        if ((c.Flags & ImGuiTableColumnFlags_DefaultSort) && !(t->LoadedFlags & ImGuiTableFlags_Sortable))
        {
            c.SortOrder = 0;
            c.SortDirection = (c.Flags & ImGuiTableColumnFlags_PreferSortDescending) ? ImGuiSortDirection_Descending : ImGuiSortDirection_Ascending;
        }
    }

    c.NameOffset = -1;
    if (label && label[0])
    {
        c.NameOffset = t->Names.Size;
        const int len = (int)strlen(label) + 1;
        t->Names.resize(t->Names.Size + len);
        memcpy(&t->Names[c.NameOffset], label, (size_t)len);
    }
}

//--- the layout, at the first row

static ImGuiID menu_id(const Table* t) { return ImHashStr("##ContextMenu", 0, t->ID); }

static void open_menu(Table* t, int column)
{
    if (!(t->Flags & (ImGuiTableFlags_Resizable | ImGuiTableFlags_Reorderable | ImGuiTableFlags_Hideable)))
        return;
    t->IsMenuOpen = true;
    t->MenuColumn = column == t->Columns.Size ? -1 : column;
    t->InstanceUsed = t->InstanceNow;
    ImGui::OpenPopupEx(menu_id(t));
}

static void draw_menu(Table* t)
{
    using namespace ImGui;
    if (!t->IsMenuOpen || t->InstanceNow != t->InstanceUsed)
        return;
    if (!BeginPopupEx(menu_id(t), ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings))
    {
        t->IsMenuOpen = false;
        return;
    }
    if (GImGui->CurrentWindow->SkipItems)
    {
        EndPopup();
        return;
    }
    bool separate = false;
    if (t->Flags & ImGuiTableFlags_Resizable)
    {
        if (t->MenuColumn >= 0 && t->MenuColumn < t->Columns.Size)
        {
            const TableColumn& c = t->Columns[t->MenuColumn];
            if (MenuItem("Size column to fit###SizeOne", NULL, false, !(c.Flags & ImGuiTableColumnFlags_NoResize) && c.Enabled))
                fit_one(t, t->MenuColumn);
        }
        const bool all_fixed = t->EnabledFixedCount == t->EnabledCount && (t->Flags & ImGuiTableFlags_SizingMask_) != ImGuiTableFlags_SizingFixedSame;
        if (MenuItem(all_fixed ? "Size all columns to fit###SizeAll" : "Size all columns to default###SizeAll"))
            fit_all(t);
        separate = true;
    }
    if (t->Flags & ImGuiTableFlags_Reorderable)
    {
        if (MenuItem("Reset order###ResetOrder", NULL, false, !t->IsDefaultOrder))
            t->IsResetOrderWanted = true;
        separate = true;
    }
    if (t->Flags & ImGuiTableFlags_Hideable)
    {
        if (separate)
            Separator();
        PushItemFlag(ImGuiItemFlags_AutoClosePopups, false);
        for (int i = 0; i < t->Columns.Size; i++)
        {
            TableColumn& c = t->Columns[i];
            if (c.Flags & ImGuiTableColumnFlags_Disabled)
                continue;
            const bool is_last = c.UserEnabled && t->EnabledCount <= 1;
            const char* name = t->name(i)[0] ? t->name(i) : "<Unknown>";
            if (MenuItem(name, NULL, c.UserEnabled, !(c.Flags & ImGuiTableColumnFlags_NoHide) && !is_last))
                c.UserEnabledNext = !c.UserEnabled;
        }
        PopItemFlag();
    }
    EndPopup();
}

static void drag_borders(Table* t)
{
    using namespace ImGui;
    const float y1 = t->WorkRect.Min.y;
    const bool only_header = (t->Flags & ImGuiTableFlags_NoBordersInBody) != 0;
    const float y2 = only_header ? y1 + t->instance().HeaderHeight : ImMax(t->OuterRect.Max.y, y1 + t->instance().OuterHeight);
    if (only_header && !t->IsUsingHeaders)
        return;
    for (int i : t->Order)
    {
        const TableColumn& c = t->Columns[i];
        if (!c.Enabled || (c.Flags & (ImGuiTableColumnFlags_NoResize | ImGuiTableColumnFlags_NoDirectResize_)) || (!c.Visible && t->LastResized != i))
            continue;
        const ImGuiID id = t->instance().ID + 1 + i;
        const ImRect r(c.MaxX - ResizeHalfWidth, y1, c.MaxX + ResizeHalfWidth, y2);
        ItemAdd(r, id, NULL, ImGuiItemFlags_NoNav);
        bool hovered = false, held = false;
        const bool pressed = ButtonBehavior(r, id, &hovered, &held, ImGuiButtonFlags_FlattenChildren | ImGuiButtonFlags_PressedOnClick | ImGuiButtonFlags_PressedOnDoubleClick | ImGuiButtonFlags_NoNavFocus);
        if (pressed && IsMouseDoubleClicked(0))
        {
            fit_one(t, i);
            ClearActiveID();
            held = false;
        }
        if (held)
        {
            if (t->LastResized == -1)
                t->ResizeKeepX2 = t->LastEnabled != -1 ? t->Columns[t->LastEnabled].MaxX : -FLT_MAX;
            t->Resized = i;
            t->InstanceUsed = t->InstanceNow;
        }
        if (held || (hovered && GImGui->HoveredIdTimer > ResizeHoverTime))
        {
            t->HoveredBorder = i;
            SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
    }
}

static void update_layout(Table* t)
{
    ImGuiContext& g = *GImGui;
    const int count = t->Columns.Size;
    const int sizing = t->Flags & ImGuiTableFlags_SizingMask_;
    const float around_cell = t->CellPaddingX * 2.0f;

    //--- who is there, and how wide they would like to be
    t->IsDefaultOrder = true;
    t->EnabledCount = 0;
    t->FirstEnabled = t->LastEnabled = -1;
    t->MinColumnWidth = ImMax(1.0f, g.Style.FramePadding.x);
    int fixed = 0, stretched = 0;
    bool is_fitting = false, has_resizable = false;
    float stretch_auto_sum = 0.0f, fixed_auto_max = 0.0f;
    for (int o = 0; o < count; o++)
    {
        const int i = t->Order[o];
        TableColumn& c = t->Columns[i];
        if (i != o)
            t->IsDefaultOrder = false;
        if (i >= t->DeclaredCount)
        {
            set_column_flags(t, c, 0);
            c.NameOffset = -1;
            c.UserID = 0;
            c.InitWidthOrWeight = -1.0f;
        }
        if (!(t->Flags & ImGuiTableFlags_Hideable) || (c.Flags & ImGuiTableColumnFlags_NoHide))
            c.UserEnabledNext = true;
        if (c.UserEnabled != c.UserEnabledNext)
        {
            c.UserEnabled = c.UserEnabledNext;
            t->IsSettingsDirty = true;
        }
        c.Enabled = c.UserEnabled && !(c.Flags & ImGuiTableColumnFlags_Disabled);
        if ((c.SortOrder != -1 && !c.Enabled) || (c.SortOrder > 0 && !(t->Flags & ImGuiTableFlags_SortMulti)))
            t->IsSortDirty = true;
        const bool is_fixed = (c.Flags & ImGuiTableColumnFlags_WidthFixed) != 0;
        if ((is_fixed ? c.WidthRequest : c.StretchWeight) < 0.0f)
            c.AutoFitFrames = c.KeepDrawingFrames = 7;
        if (!c.Enabled)
        {
            c.PlaceAmongEnabled = -1;
            continue;
        }

        c.Prev = t->LastEnabled;
        c.Next = -1;
        (t->LastEnabled != -1 ? t->Columns[t->LastEnabled].Next : t->FirstEnabled) = i;
        t->LastEnabled = i;
        c.PlaceAmongEnabled = t->EnabledCount++;

        if (!c.KeepWidthAuto && t->InstanceNow == 0)
            c.WidthAuto = width_auto(t, c);
        const bool resizable = !(c.Flags & ImGuiTableColumnFlags_NoResize);
        has_resizable |= resizable;
        if (is_fixed && c.InitWidthOrWeight > 0.0f && !resizable)
            c.WidthAuto = c.InitWidthOrWeight;
        is_fitting |= c.AutoFitFrames != 0;
        if (is_fixed)
        {
            fixed_auto_max = ImMax(fixed_auto_max, c.WidthAuto);
            fixed++;
        }
        else
        {
            stretch_auto_sum += c.WidthAuto;
            stretched++;
        }
    }
    t->EnabledFixedCount = fixed;
    if ((t->Flags & ImGuiTableFlags_Sortable) && !(t->Flags & ImGuiTableFlags_SortTristate))
    {
        bool sorted = false;
        for (const TableColumn& c : t->Columns)
            sorted |= c.SortOrder != -1;
        t->IsSortDirty |= !sorted;
    }
    if (is_fitting)
    {
        if (t->Outer != t->Inner)
            t->Inner->SkipItems = false;
        t->IsSettingsDirty = true;
    }

    //--- fixed ones get that, the stretched share the rest
    float taken = 0.0f, weights = 0.0f;
    t->FirstStretched = t->LastStretched = -1;
    for (int i : t->Order)
    {
        TableColumn& c = t->Columns[i];
        if (!c.Enabled)
            continue;
        const bool resizable = !(c.Flags & ImGuiTableColumnFlags_NoResize);
        if (c.Flags & ImGuiTableColumnFlags_WidthFixed)
        {
            const bool same = sizing == ImGuiTableFlags_SizingFixedSame && (c.AutoFitFrames != 0 || !resizable);
            if (c.AutoFitFrames != 0 || (!resizable && c.WantsItems))
                c.WidthRequest = same ? fixed_auto_max : c.WidthAuto;
            // text that is wrapped has no width before it has some room
            if (c.AutoFitFrames > 1 && t->IsInitializing && !c.KeepWidthAuto)
                c.WidthRequest = ImMax(c.WidthRequest, t->MinColumnWidth * 4.0f);
            taken += c.WidthRequest;
        }
        else
        {
            if (c.AutoFitFrames != 0 || c.StretchWeight < 0.0f || !resizable)
                c.StretchWeight = c.InitWidthOrWeight > 0.0f ? c.InitWidthOrWeight : sizing == ImGuiTableFlags_SizingStretchProp ? c.WidthAuto / stretch_auto_sum * stretched : 1.0f;
            weights += c.StretchWeight;
            if (t->FirstStretched == -1)
                t->FirstStretched = i;
            t->LastStretched = i;
        }
        c.KeepWidthAuto = false;
        taken += around_cell;
    }
    t->StretchSum = weights;

    const ImRect work = t->WorkRect;
    const float spacings = t->OuterPaddingX * 2.0f + (t->SpacingX1 + t->SpacingX2) * (t->EnabledCount - 1);
    // the bar comes back in the next frame: no jump to and fro
    const float bar = t->ScrollbarYPrev && !t->Inner->ScrollbarY ? g.Style.ScrollbarSize : 0.0f;
    const bool in_view = (t->Flags & ImGuiTableFlags_ScrollX) && t->InnerWidth == 0.0f;
    const float room = ImMax(1.0f, (in_view ? t->InnerClipRect.GetWidth() : work.GetWidth()) - bar) - spacings - taken;
    float left = room;
    for (TableColumn& c : t->Columns)
    {
        if (!c.Enabled)
            continue;
        if (c.Flags & ImGuiTableColumnFlags_WidthStretch)
        {
            c.WidthRequest = IM_TRUNC(ImMax(room * (c.StretchWeight / weights), t->MinColumnWidth) + 0.01f);
            left -= c.WidthRequest;
        }
        if (c.Next == -1 && t->FirstStretched != -1)
            c.Flags |= ImGuiTableColumnFlags_NoDirectResize_;
        c.WidthGiven = ImTrunc(ImMax(c.WidthRequest, t->MinColumnWidth));
    }
    // the pixels lost to rounding, from the right
    if (!(t->Flags & ImGuiTableFlags_PreciseWidths) && weights > 0.0f)
        for (int o = count - 1; o >= 0 && left >= 1.0f; o--)
        {
            TableColumn& c = t->Columns[t->Order[o]];
            if (!c.Enabled || !(c.Flags & ImGuiTableColumnFlags_WidthStretch))
                continue;
            c.WidthRequest += 1.0f;
            c.WidthGiven += 1.0f;
            left -= 1.0f;
        }

    //--- places
    ImGuiTable::Instance& here = t->instance();
    t->HoveredBody = t->HoveredBorder = -1;
    const ImRect mouse_rect(t->OuterRect.Min, ImVec2(t->OuterRect.Max.x, ImMax(t->OuterRect.Max.y, t->OuterRect.Min.y + here.OuterHeight)));
    const ImGuiID active = g.ActiveId;
    g.ActiveId = 0;                              // also while something is held
    const bool is_hovered = ImGui::ItemHoverable(mouse_rect, 0, 0);
    g.ActiveId = active;
    const float mouse_x = g.IO.MousePos.x;

    bool any_items = false;
    float x = work.Min.x + t->OuterPaddingX - t->SpacingX1;
    for (int i : t->Order)
    {
        TableColumn& c = t->Columns[i];
        c.Flags &= ~ImGuiTableColumnFlags_StatusMask_;
        if (!c.Enabled)
        {
            c.MinX = c.MaxX = c.WorkMinX = x;
            c.WidthGiven = 0.0f;
            c.ClipRect = ImRect(x, work.Min.y, x, FLT_MAX);
            c.ClipRect.ClipWithFull(t->InnerClipRect);
            c.Visible = c.WantsItems = false;
            c.SkipItems = true;
            c.ItemWidth = 1.0f;
            continue;
        }
        const float last_work_x = c.WorkMinX;
        c.MinX = x;
        c.WidthMax = width_max(t, c);
        c.WidthGiven = ImMax(ImMin(c.WidthGiven, c.WidthMax), ImMin(c.WidthRequest, t->MinColumnWidth));
        c.MaxX = x + c.WidthGiven + t->SpacingX1 + t->SpacingX2 + around_cell;
        c.WorkMinX = c.MinX + t->CellPaddingX + t->SpacingX1;
        c.WorkMaxX = c.MaxX - t->CellPaddingX - t->SpacingX2;
        c.ItemWidth = ImTrunc(c.WidthGiven * 0.65f);
        c.ClipRect = ImRect(c.MinX, work.Min.y, c.MaxX, FLT_MAX);
        c.ClipRect.ClipWithFull(t->InnerClipRect);
        c.Visible = c.ClipRect.Max.x > c.ClipRect.Min.x;
        c.WantsItems = c.Visible || c.AutoFitFrames != 0 || c.KeepDrawingFrames != 0;
        c.SkipItems = t->HostSkipItems;
        any_items |= c.WantsItems && !c.SkipItems;

        c.Flags |= ImGuiTableColumnFlags_IsEnabled;
        if (c.Visible)
            c.Flags |= ImGuiTableColumnFlags_IsVisible;
        if (c.SortOrder != -1)
            c.Flags |= ImGuiTableColumnFlags_IsSorted;
        if (is_hovered && mouse_x >= c.ClipRect.Min.x && mouse_x < c.ClipRect.Max.x)
        {
            c.Flags |= ImGuiTableColumnFlags_IsHovered;
            t->HoveredBody = i;
        }

        if (t->InstanceNow == 0)
        {
            c.ContentMaxX = c.HeaderMaxX = c.HeaderIdealMaxX = c.WorkMinX;
            if (!t->HostSkipItems)
            {
                c.AutoFitFrames >>= 1;
                c.KeepDrawingFrames >>= 1;
            }
        }
        else
        {
            c.ContentMaxX += c.WorkMinX - last_work_x;
            c.HeaderMaxX += c.WorkMinX - last_work_x;
            c.HeaderIdealMaxX += c.WorkMinX - last_work_x;
        }
        x = c.MaxX;
    }
    // something has to be drawn to know how high the rows are
    if (!any_items && t->FirstEnabled != -1)
    {
        t->Columns[t->FirstEnabled].WantsItems = true;
        t->Columns[t->FirstEnabled].SkipItems = false;
    }

    const float right = t->LastEnabled != -1 ? ImMax(work.Min.x, t->Columns[t->LastEnabled].ClipRect.Max.x) : work.Min.x;
    if (is_hovered && t->HoveredBody == -1 && mouse_x >= right)
        t->HoveredBody = count;
    if (!has_resizable)
        t->Flags &= ~ImGuiTableFlags_Resizable;
    t->WasActiveIdAlive = g.ActiveIdIsAlive != 0;
    if (t->LastStretched != -1)
        t->Flags &= ~ImGuiTableFlags_NoHostExtendX;
    if (t->Flags & ImGuiTableFlags_NoHostExtendX)
    {
        t->OuterRect.Max.x = t->WorkRect.Max.x = right;
        t->InnerClipRect.Max.x = ImMin(t->InnerClipRect.Max.x, right);
    }
    ImGuiWindow* inner = t->Inner;
    inner->ParentWorkRect = t->WorkRect;
    t->BorderX1 = t->InnerClipRect.Min.x;
    t->BorderX2 = t->InnerClipRect.Max.x;
    float bottom = t->OuterRect.Max.y;
    if (!(t->Flags & ImGuiTableFlags_NoHostExtendY))
        bottom = ImMax(inner->ContentRegionRect.Max.y, (t->Flags & ImGuiTableFlags_ScrollY) ? 0.0f : bottom);
    inner->WorkRect.Max.y = ImClamp(bottom - g.Style.CellPadding.y, inner->WorkRect.Min.y, inner->WorkRect.Max.y);

    //--- a channel for each column that is seen, one for all the others
    const bool one = (t->Flags & ImGuiTableFlags_NoClip) != 0;
    int channel = 2;
    for (TableColumn& c : t->Columns)
        if (c.Visible)
            c.Channel = one ? 2 : channel++;
    if (one)
        channel = 3;
    for (TableColumn& c : t->Columns)
        if (!c.Visible)
            c.Channel = channel;
    t->Splitter.Split(inner->DrawList, channel + 1);
    t->BgClipRect = t->InnerClipRect;
    t->OuterClipRect = t->Outer->ClipRect;

    if (t->Flags & ImGuiTableFlags_Resizable)
        drag_borders(t);
    here.HeaderHeight = 0.0f;
    t->IsLayoutLocked = true;
    t->IsUsingHeaders = false;

    t->Highlighted = -1;
    if (t->IsMenuOpen && t->MenuColumn != -1 && t->InstanceUsed == t->InstanceNow)
        t->Highlighted = t->MenuColumn;
    else if ((t->Flags & ImGuiTableFlags_HighlightHoveredColumn) && t->HoveredBody != count && t->HoveredBorder == -1 && (g.ActiveId == 0 || t->IsActiveIdInTable || g.DragDropActive))
        t->Highlighted = t->HoveredBody;

    draw_menu(t);
    if (t->IsSortDirty && (t->Flags & ImGuiTableFlags_Sortable))
        clean_sorting(t);

    if (one)
        t->Splitter.SetCurrentChannel(inner->DrawList, 2);
    else
        inner->DrawList->PushClipRect(inner->InnerClipRect.Min, inner->InnerClipRect.Max, false);
}

//--- rows and cells

static void end_cell(Table* t)
{
    ImGuiWindow* w = t->Inner;
    TableColumn& c = t->Columns[t->CurrentColumn];
    float& right = (t->RowFlags & ImGuiTableRowFlags_Headers) ? c.HeaderMaxX : c.ContentMaxX;
    right = ImMax(right, w->DC.CursorMaxPos.x);
    if (c.Enabled)
        t->RowY2 = ImMax(t->RowY2, w->DC.CursorMaxPos.y + t->RowPaddingY);
    c.ItemWidth = w->DC.ItemWidth;
    t->RowBaseline = ImMax(t->RowBaseline, w->DC.PrevLineTextBaseOffset);
}

static void begin_cell(Table* t, int column)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = t->Inner;
    TableColumn& c = t->Columns[column];
    t->CurrentColumn = column;

    ImGuiWindowTempData& dc = w->DC;
    const float x = c.WorkMinX + ((c.Flags & ImGuiTableColumnFlags_IndentEnable) ? t->RowIndent : 0.0f);
    dc.CursorPos = ImVec2(x, t->RowY1 + t->RowPaddingY);
    dc.CursorMaxPos.x = dc.CursorPosPrevLine.x = x;
    dc.ColumnsOffset = x - w->Pos.x - dc.Indent;
    dc.CurrLineTextBaseOffset = t->RowBaseline;
    dc.ItemWidth = c.ItemWidth;
    w->WorkRect.Min = ImVec2(c.WorkMinX, dc.CursorPos.y);
    w->WorkRect.Max.x = c.WorkMaxX;
    w->SkipItems = c.SkipItems;
    if (c.SkipItems)
    {
        g.LastItemData.ID = 0;
        g.LastItemData.StatusFlags = 0;
    }
    if (!(t->Flags & ImGuiTableFlags_NoClip))
        ImGui::SetWindowClipRectBeforeSetChannel(w, c.ClipRect);
    t->Splitter.SetCurrentChannel(w->DrawList, c.Channel);
}

static void set_cell_color(Table* t, int column, ImU32 color)
{
    if (t->RowY1 > t->InnerClipRect.Max.y || !t->Columns[column].Visible)
        return;
    if (t->CellColors.Size == 0 || t->CellColors.back().Column != column)
        t->CellColors.push_back({ color, column });
    else
        t->CellColors.back().Color = color;
}

static ImRect cell_rect(const Table* t, int column)
{
    const TableColumn& c = t->Columns[column];
    return ImRect(ImMax(c.MinX, t->WorkRect.Min.x), t->RowY1, ImMin(c.MaxX, t->WorkRect.Max.x), t->RowY2);
}

void ImGui::TableEndRow(ImGuiTable* t)
{
    ImGuiContext& g = *GImGui;
    if (!t)
        t = g.CurrentTable;
    if (!t || !t->IsInsideRow)
        return;
    ImGuiWindow* w = t->Inner;
    if (t->CurrentColumn != -1)
        end_cell(t);
    w->DC.CursorPos.y = t->RowY2;

    const float y1 = t->RowY1, y2 = t->RowY2;
    const bool is_header = (t->RowFlags & ImGuiTableRowFlags_Headers) != 0, after_header = (t->LastRowFlags & ImGuiTableRowFlags_Headers) != 0;
    if (is_header && (t->CurrentRow == 0 || after_header))
        t->instance().HeaderHeight += y2 - y1;

    if (y2 >= t->InnerClipRect.Min.y && y1 <= t->InnerClipRect.Max.y)
    {
        ImU32 color = 0, border = 0;
        if (t->RowColor[0] != NoColor)
            color = t->RowColor[0];
        else if (t->Flags & ImGuiTableFlags_RowBg)
            color = GetColorU32((t->RowColorCounter & 1) ? ImGuiCol_TableRowBgAlt : ImGuiCol_TableRowBg);
        if (t->CurrentRow > 0 && (t->Flags & ImGuiTableFlags_BordersInnerH))
            border = after_header ? t->BorderStrong : t->BorderLight;

        ImDrawList* list = w->DrawList;
        if (color || border || t->CellColors.Size > 0)
        {
            if (!(t->Flags & ImGuiTableFlags_NoClip))
                list->_CmdHeader.ClipRect = t->OuterClipRect.ToVec4();
            t->Splitter.SetCurrentChannel(list, 0);
        }
        ImRect row(t->WorkRect.Min.x, y1, t->WorkRect.Max.x, y2);
        row.ClipWith(t->BgClipRect);
        if (color && row.Min.y < row.Max.y)
            list->AddRectFilled(row.Min, row.Max, color);
        for (const ImGuiTable::CellColor& cell : t->CellColors)
        {
            const TableColumn& c = t->Columns[cell.Column];
            ImRect r = cell_rect(t, cell.Column);
            r.ClipWith(t->BgClipRect);
            r.Min.x = ImMax(r.Min.x, c.ClipRect.Min.x);
            r.Max.x = ImMin(r.Max.x, c.MaxX);
            if (r.Min.y < r.Max.y)
                list->AddRectFilled(r.Min, r.Max, cell.Color);
        }
        if (border && y1 >= t->BgClipRect.Min.y && y1 < t->BgClipRect.Max.y)
            list->AddLine(ImVec2(t->BorderX1, y1), ImVec2(t->BorderX2, y1), border, BorderSize);
    }
    if (!is_header)
        t->RowColorCounter++;
    t->IsInsideRow = false;
}

void ImGui::TableNextRow(ImGuiTableRowFlags row_flags, float min_height)
{
    ImGuiContext& g = *GImGui;
    Table* t = g.CurrentTable;
    if (!t)
        return;
    if (!t->IsLayoutLocked)
        update_layout(t);
    TableEndRow(t);

    ImGuiWindow* w = t->Inner;
    t->LastRowFlags = t->RowFlags;
    t->RowFlags = row_flags;
    t->RowPaddingY = g.Style.CellPadding.y;
    t->RowMinHeight = min_height;
    t->CurrentRow++;
    t->CurrentColumn = -1;
    t->RowColor[0] = t->RowColor[1] = NoColor;
    t->CellColors.resize(0);
    t->IsInsideRow = true;
    t->RowBaseline = 0.0f;
    t->RowIndent = w->DC.Indent - t->HostIndent;
    t->RowY1 = t->RowY2;

    ImGuiWindowTempData& dc = w->DC;
    dc.PrevLineTextBaseOffset = 0.0f;
    dc.CursorPosPrevLine = ImVec2(dc.CursorPos.x, dc.CursorPos.y + t->RowPaddingY);
    dc.PrevLineSize = dc.CurrLineSize = ImVec2(0.0f, 0.0f);
    dc.IsSameLine = dc.IsSetPos = false;
    dc.CursorMaxPos.y = t->RowY1;

    if (row_flags & ImGuiTableRowFlags_Headers)
    {
        if (t->RowY1 <= t->InnerClipRect.Max.y)
            t->RowColor[0] = GetColorU32(ImGuiCol_TableHeaderBg);
        if (t->CurrentRow == 0)
            t->IsUsingHeaders = true;
    }
    t->RowY2 = ImMax(t->RowY1 + t->RowPaddingY * 2.0f, t->RowY1 + min_height);
    w->SkipItems = true;                         // until a cell
}

bool ImGui::TableNextColumn()
{
    Table* t = GImGui->CurrentTable;
    if (!t)
        return false;
    int next = t->CurrentColumn + 1;
    if (!t->IsInsideRow || next >= t->Columns.Size)
    {
        TableNextRow();
        next = 0;
    }
    else if (t->CurrentColumn != -1)
        end_cell(t);
    begin_cell(t, next);
    return t->Columns[next].WantsItems;
}

bool ImGui::TableSetColumnIndex(int column)
{
    Table* t = GImGui->CurrentTable;
    if (!t || column < 0 || column >= t->Columns.Size)
        return false;
    if (t->CurrentColumn != column)
    {
        if (t->CurrentColumn != -1)
            end_cell(t);
        begin_cell(t, column);
    }
    return t->Columns[column].WantsItems;
}

int ImGui::TableGetColumnIndex()
{
    Table* t = GImGui->CurrentTable;
    return t ? t->CurrentColumn : 0;
}

void ImGui::TablePushBackgroundChannel()
{
    ImGuiWindow* w = GImGui->CurrentWindow;
    Table* t = GImGui->CurrentTable;
    t->ClipBeforeBackground = w->ClipRect;
    SetWindowClipRectBeforeSetChannel(w, t->HostClipRect);
    t->Splitter.SetCurrentChannel(w->DrawList, 1);
}

void ImGui::TablePopBackgroundChannel()
{
    ImGuiWindow* w = GImGui->CurrentWindow;
    Table* t = GImGui->CurrentTable;
    SetWindowClipRectBeforeSetChannel(w, t->ClipBeforeBackground);
    t->Splitter.SetCurrentChannel(w->DrawList, t->Columns[t->CurrentColumn].Channel);
}

//--- headers

static void draw_header(Table* t, const char* label)
{
    using namespace ImGui;
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = g.CurrentWindow;
    if (w->SkipItems)
        return;
    const int column = t->CurrentColumn;
    TableColumn& c = t->Columns[column];
    const char* label_end = FindRenderedTextEnd(label);
    const ImVec2 label_size = CalcTextSize(label, label_end, true);
    const ImVec2 label_pos = w->DC.CursorPos;
    const ImRect cell = cell_rect(t, column);
    const float label_height = ImMax(label_size.y, t->RowMinHeight - t->RowPaddingY * 2.0f);

    //--- room for the arrow and, when more are sorted, its number
    const bool sortable = (t->Flags & ImGuiTableFlags_Sortable) && !(c.Flags & ImGuiTableColumnFlags_NoSort);
    const float arrow_scale = 0.65f;
    float arrow_width = 0.0f, number_width = 0.0f;
    char number[12] = "";
    if (sortable)
    {
        arrow_width = ImTrunc(g.FontSize * arrow_scale + g.Style.FramePadding.x);
        if (c.SortOrder > 0)
        {
            ImFormatString(number, sizeof(number), "%d", c.SortOrder + 1);
            number_width = g.Style.ItemInnerSpacing.x + CalcTextSize(number).x;
        }
    }
    const float right = label_pos.x + label_size.x + number_width + arrow_width;
    c.HeaderMaxX = ImMax(c.HeaderMaxX, sortable && c.SortOrder != -1 ? cell.Max.x : ImMin(right, cell.Max.x));
    c.HeaderIdealMaxX = ImMax(c.HeaderIdealMaxX, right);

    const ImGuiID id = w->GetID(label);
    const ImRect bb(cell.Min, ImVec2(cell.Max.x, ImMax(cell.Max.y, cell.Min.y + label_height + g.Style.CellPadding.y * 2.0f)));
    ItemSize(ImVec2(0.0f, label_height));
    if (!ItemAdd(bb, id))
        return;

    bool hovered, held;
    const bool pressed = ButtonBehavior(bb, id, &hovered, &held, ImGuiButtonFlags_AllowOverlap);
    if (held || hovered || t->Highlighted == column)
        set_cell_color(t, column, GetColorU32(held ? ImGuiCol_HeaderActive : hovered ? ImGuiCol_HeaderHovered : ImGuiCol_Header));
    RenderNavCursor(bb, id, ImGuiNavRenderCursorFlags_Compact | ImGuiNavRenderCursorFlags_NoRounding);
    if (held)
        t->HeldHeader = column;
    w->DC.CursorPos.y -= g.Style.ItemSpacing.y * 0.5f;

    // dragged over its neighbour they change places
    if (held && (t->Flags & ImGuiTableFlags_Reorderable) && IsMouseDragging(0) && !g.DragDropActive)
    {
        t->Reordered = column;
        t->InstanceUsed = t->InstanceNow;
        const float dx = g.IO.MouseDelta.x, x = g.IO.MousePos.x;
        const int dir = dx < 0.0f && x < cell.Min.x ? -1 : dx > 0.0f && x > cell.Max.x ? 1 : 0;
        const int other = dir < 0 ? c.Prev : dir > 0 ? c.Next : -1;
        if (other != -1 && !((c.Flags | t->Columns[other].Flags) & ImGuiTableColumnFlags_NoReorder))
            t->ReorderDir = dir;
    }

    const float text_right = ImMax(cell.Max.x - arrow_width - number_width, label_pos.x);
    if (sortable)
    {
        if (c.SortOrder != -1)
        {
            float x = ImMax(cell.Min.x, cell.Max.x - arrow_width - number_width);
            if (c.SortOrder > 0)
            {
                PushStyleColor(ImGuiCol_Text, GetColorU32(ImGuiCol_Text, 0.70f));
                RenderText(ImVec2(x + g.Style.ItemInnerSpacing.x, label_pos.y), number);
                PopStyleColor();
                x += number_width;
            }
            RenderArrow(w->DrawList, ImVec2(x, label_pos.y), GetColorU32(ImGuiCol_Text), c.SortDirection == ImGuiSortDirection_Ascending ? ImGuiDir_Up : ImGuiDir_Down, arrow_scale);
        }
        if (pressed && t->Reordered != column)
            sort_clicked(t, column, g.IO.KeyShift);
    }

    RenderTextEllipsis(w->DrawList, label_pos, ImVec2(text_right, label_pos.y + label_height + g.Style.FramePadding.y), text_right, text_right, label, label_end, &label_size);
    if (label_size.x > text_right - label_pos.x && hovered && g.ActiveId == 0 && IsItemHovered(ImGuiHoveredFlags_ForTooltip))
        SetTooltip("%.*s", (int)(label_end - label), label);
    if (IsMouseReleased(1) && IsItemHovered())
        open_menu(t, column);
    GTestInfo(id, label);
}

void ImGui::TableHeadersRow()
{
    ImGuiContext& g = *GImGui;
    Table* t = g.CurrentTable;
    if (!t)
        return;
    if (!t->IsLayoutLocked)
        update_layout(t);

    float height = g.FontSize;
    for (int i = 0; i < t->Columns.Size; i++)
        if (t->Columns[i].Enabled && !(t->Columns[i].Flags & ImGuiTableColumnFlags_NoHeaderLabel))
            height = ImMax(height, CalcTextSize(t->name(i)).y);
    height += g.Style.CellPadding.y * 2.0f;

    TableNextRow(ImGuiTableRowFlags_Headers, height);
    const float y = t->Inner->DC.CursorPos.y;
    if (t->HostSkipItems)
        return;
    for (int i = 0; i < t->Columns.Size; i++)
    {
        if (!TableSetColumnIndex(i))
            continue;
        PushID(i);
        draw_header(t, (t->Columns[i].Flags & ImGuiTableColumnFlags_NoHeaderLabel) ? "" : t->name(i));
        PopID();
    }
    // right of the last one
    if (IsMouseReleased(1) && t->HoveredBody == t->Columns.Size && g.IO.MousePos.y >= y && g.IO.MousePos.y < y + height)
        open_menu(t, t->Columns.Size);
}

//--- end

static void draw_borders(Table* t)
{
    if (!t->Outer->ClipRect.Overlaps(t->OuterRect))
        return;
    ImDrawList* list = t->Inner->DrawList;
    t->Splitter.SetCurrentChannel(list, 0);
    list->PushClipRect(t->Outer->ClipRect.Min, t->Outer->ClipRect.Max, false);

    const float y1 = ImMax(t->InnerRect.Min.y, t->WorkRect.Min.y) + ((t->Flags & ImGuiTableFlags_BordersOuterH) ? 1.0f : 0.0f);
    const float y2_body = t->InnerRect.Max.y;
    const float y2_head = t->IsUsingHeaders ? ImMin(y2_body, t->WorkRect.Min.y + t->instance().HeaderHeight) : y1;
    const bool only_header = (t->Flags & (ImGuiTableFlags_NoBordersInBody | ImGuiTableFlags_NoBordersInBodyUntilResize)) != 0;
    if (t->Flags & ImGuiTableFlags_BordersInnerV)
        for (int i : t->Order)
        {
            const TableColumn& c = t->Columns[i];
            const bool hovered = t->HoveredBorder == i, resized = t->Resized == i && t->InstanceUsed == t->InstanceNow;
            if (!c.Enabled || (c.MaxX > t->InnerClipRect.Max.x && !resized) || c.MaxX <= c.ClipRect.Min.x)
                continue;
            // the last one only has a border that can be dragged
            const bool resizable = !(c.Flags & (ImGuiTableColumnFlags_NoResize | ImGuiTableColumnFlags_NoDirectResize_));
            if (c.Next == -1 && !resizable && ((t->Flags & ImGuiTableFlags_SizingMask_) != ImGuiTableFlags_SizingFixedSame || (t->Flags & ImGuiTableFlags_NoHostExtendX)))
                continue;
            const float y2 = hovered || resized || !only_header ? y2_body : y2_head;
            const ImU32 col = resized ? ImGui::GetColorU32(ImGuiCol_SeparatorActive) : hovered ? ImGui::GetColorU32(ImGuiCol_SeparatorHovered) : only_header ? t->BorderStrong : t->BorderLight;
            if (y2 > y1)
                list->AddLine(ImVec2(c.MaxX, y1), ImVec2(c.MaxX, y2), col, BorderSize);
        }

    const ImRect& r = t->OuterRect;
    const int outer = t->Flags & ImGuiTableFlags_BordersOuter;
    if (outer == ImGuiTableFlags_BordersOuter)
        list->AddRect(r.Min, r.Max, t->BorderStrong, 0.0f, 0, BorderSize);
    else if (outer == ImGuiTableFlags_BordersOuterV)
    {
        list->AddLine(r.Min, r.GetBL(), t->BorderStrong, BorderSize);
        list->AddLine(r.GetTR(), r.Max, t->BorderStrong, BorderSize);
    }
    else if (outer == ImGuiTableFlags_BordersOuterH)
    {
        list->AddLine(r.Min, r.GetTR(), t->BorderStrong, BorderSize);
        list->AddLine(r.GetBL(), r.Max, t->BorderStrong, BorderSize);
    }
    // below the last row
    const float y = t->RowY2;
    if ((t->Flags & ImGuiTableFlags_BordersInnerH) && y < r.Max.y && y >= t->BgClipRect.Min.y && y < t->BgClipRect.Max.y)
        list->AddLine(ImVec2(t->BorderX1, y), ImVec2(t->BorderX2, y), t->BorderLight, BorderSize);
    list->PopClipRect();
}

// Columns whose content fits need no clipping of their own: with the same clip rect they become one draw
static void join_channels(Table* t)
{
    ImVector<ImDrawChannel>& channels = t->Splitter._Channels;
    auto only_command = [&](const TableColumn& c) -> ImDrawCmd*
    {
        ImDrawCmd* only = NULL;
        if (!c.Visible || (!(c.Flags & ImGuiTableColumnFlags_NoClip) && ImMax(c.ContentMaxX, c.HeaderMaxX) > c.ClipRect.Max.x))
            return NULL;
        for (ImDrawCmd& cmd : channels[c.Channel]._CmdBuffer)
        {
            if (cmd.UserCallback || (only && cmd.ElemCount > 0))
                return NULL;
            if (cmd.ElemCount > 0)
                only = &cmd;
        }
        return only;
    };
    ImRect all(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (const TableColumn& c : t->Columns)
        if (ImDrawCmd* cmd = only_command(c))
            all.Add(ImRect(cmd->ClipRect));
    if (all.IsInverted())
        return;
    all.Min = ImMin(all.Min, t->HostClipRect.Min);
    all.Max.x = ImMax(all.Max.x, t->HostClipRect.Max.x);
    if (!(t->Flags & ImGuiTableFlags_NoHostExtendY))
        all.Max.y = ImMax(all.Max.y, t->HostClipRect.Max.y);

    // these first, channels are in the order of the columns
    int first = 2;
    for (const TableColumn& c : t->Columns)
        if (ImDrawCmd* cmd = only_command(c))
            cmd->ClipRect = all.ToVec4();
    const ImVec4 same = all.ToVec4();
    for (int i = 2; i < t->Splitter._Count; i++)
    {
        bool joined = false;
        for (const ImDrawCmd& cmd : channels[i]._CmdBuffer)
            if (cmd.ElemCount > 0)
            {
                joined = cmd.ClipRect == same;
                break;
            }
        if (!joined)
            continue;
        if (i != first)
        {
            char moved[sizeof(ImDrawChannel)];
            memcpy(moved, (void*)&channels[i], sizeof(moved));
            memmove((void*)&channels[first + 1], (void*)&channels[first], sizeof(ImDrawChannel) * (size_t)(i - first));
            memcpy((void*)&channels[first], moved, sizeof(moved));
        }
        first++;
    }
}

void ImGui::EndTable()
{
    ImGuiContext& g = *GImGui;
    Table* t = g.CurrentTable;
    if (!t)
        return;
    if (!t->IsLayoutLocked)
        update_layout(t);
    TableEndRow(t);

    const ImGuiTableFlags flags = t->Flags;
    ImGuiWindow* inner = t->Inner;
    ImGuiWindow* outer = t->Outer;
    ImGuiWindowTempData& dc = inner->DC;
    if ((flags & ImGuiTableFlags_ContextMenuInBody) && t->HoveredBody != -1 && !IsAnyItemHovered() && IsMouseReleased(ImGuiMouseButton_Right))
        open_menu(t, t->HoveredBody);

    //--- how large it became
    dc.PrevLineSize = t->OldPrevLineSize;
    dc.CurrLineSize = t->OldCurrLineSize;
    dc.CursorMaxPos = t->OldCursorMaxPos;
    const float content_y = t->RowY2;
    if (inner != outer)
        dc.CursorMaxPos.y = content_y;
    else if (!(flags & ImGuiTableFlags_NoHostExtendY))
        t->OuterRect.Max.y = t->InnerRect.Max.y = ImMax(t->OuterRect.Max.y, content_y);
    t->WorkRect.Max.y = ImMax(t->WorkRect.Max.y, t->OuterRect.Max.y);
    t->instance().OuterHeight = t->OuterRect.GetHeight();
    if (flags & ImGuiTableFlags_ScrollX)
    {
        float x = dc.CursorMaxPos.x;
        if (t->LastEnabled != -1)
            x = ImMax(x, t->Columns[t->LastEnabled].WorkMaxX + t->CellPaddingX + t->OuterPaddingX - ((flags & ImGuiTableFlags_BordersOuterV) ? BorderSize : 0.0f));
        if (t->Resized != -1)
            x = ImMax(x, t->ResizeKeepX2);       // it does not scroll while a border is dragged
        dc.CursorMaxPos.x = x;
    }

    //--- all channels into one list
    if (!(flags & ImGuiTableFlags_NoClip))
        inner->DrawList->PopClipRect();
    inner->ClipRect = ImRect(inner->DrawList->_ClipRectStack.back());
    if (flags & ImGuiTableFlags_Borders)
        draw_borders(t);
    t->Splitter.SetCurrentChannel(inner->DrawList, 0);
    if (!(flags & ImGuiTableFlags_NoClip))
        join_channels(t);
    t->Splitter.Merge(inner->DrawList);

    //--- how wide it would like to be
    float fixed = 0.0f, stretched = 0.0f, stretched_least = 0.0f;
    for (const TableColumn& c : t->Columns)
    {
        if (!c.Enabled)
            continue;
        const bool is_fixed = (c.Flags & ImGuiTableColumnFlags_WidthFixed) != 0, resizable = !(c.Flags & ImGuiTableColumnFlags_NoResize);
        const float w = is_fixed && resizable ? c.WidthRequest : width_auto(t, c);
        (is_fixed ? fixed : stretched) += w;
        if (!is_fixed && !resizable)
            stretched_least = ImMax(stretched_least, w / (c.StretchWeight / t->StretchSum));
    }
    t->AutoFitWidth = t->OuterPaddingX * 2.0f + (t->SpacingX1 + t->SpacingX2) * (t->EnabledCount - 1) + t->CellPaddingX * 2.0f * t->EnabledCount + fixed + ImMax(stretched, stretched_least);

    //--- a column just resized stays in view
    if (!(flags & ImGuiTableFlags_ScrollX) && inner != outer)
        inner->Scroll.x = 0.0f;
    else if (t->LastResized != -1 && t->Resized == -1 && inner->ScrollbarX && t->InstanceUsed == t->InstanceNow)
    {
        const float neighbour = t->MinColumnWidth + t->CellPaddingX * 2.0f;
        const TableColumn& c = t->Columns[t->LastResized];
        if (c.MaxX < t->InnerClipRect.Min.x)
            SetScrollFromPosX(inner, c.MaxX - inner->Pos.x - neighbour, 1.0f);
        else if (c.MaxX > t->InnerClipRect.Max.x)
            SetScrollFromPosX(inner, c.MaxX - inner->Pos.x + neighbour, 1.0f);
    }
    if (t->Resized != -1 && t->InstanceNow == t->InstanceUsed)
    {
        const float x = g.IO.MousePos.x - g.ActiveIdClickOffset.x + ResizeHalfWidth;
        t->ResizedNextWidth = ImTrunc(x - t->Columns[t->Resized].MinX - t->SpacingX1 - t->CellPaddingX * 2.0f);
    }
    t->IsActiveIdInTable = g.ActiveIdIsAlive != 0 && !t->WasActiveIdAlive;

    if (t->InstanceNow > 0)
        PopID();
    PopID();

    //--- back to the window it is in
    const float old_max_x = outer->DC.CursorMaxPos.x, old_max_y = outer->DC.CursorMaxPos.y;
    inner->WorkRect = t->OldWorkRect;
    inner->ParentWorkRect = t->OldParentWorkRect;
    inner->SkipItems = t->HostSkipItems;
    outer->DC.CursorPos = t->OuterRect.Min;
    outer->DC.ItemWidth = t->OldItemWidth;
    outer->DC.ItemWidthStack.Size = t->OldItemWidthStackSize;
    outer->DC.ColumnsOffset = t->OldColumnsOffset;
    g.TableStack.find_erase(t);
    g.CurrentTable = NULL;
    if (inner != outer)
    {
        dc.HasNavItems = true;                   // the keyboard can scroll it
        EndChild();
    }
    else
    {
        ItemSize(t->OuterRect.GetSize());
        ItemAdd(t->OuterRect, 0);
    }

    // a window that fits its content goes by the columns, not by what they were stretched to
    ImGuiWindowTempData& odc = outer->DC;
    const float right = t->OuterRect.Min.x + t->AutoFitWidth;
    if (flags & ImGuiTableFlags_NoHostExtendX)
        odc.CursorMaxPos.x = ImMax(old_max_x, right);
    else if (t->UserOuterSize.x <= 0.0f)
    {
        const float bar = (flags & ImGuiTableFlags_ScrollY) ? inner->ScrollbarSizes.x : 0.0f;
        odc.IdealMaxPos.x = ImMax(odc.IdealMaxPos.x, right + bar - t->UserOuterSize.x);
        odc.CursorMaxPos.x = ImMax(old_max_x, ImMin(t->OuterRect.Max.x, right + bar));
    }
    else
        odc.CursorMaxPos.x = ImMax(old_max_x, t->OuterRect.Max.x);
    if (t->UserOuterSize.y <= 0.0f)
    {
        const float bar = (flags & ImGuiTableFlags_ScrollX) ? inner->ScrollbarSizes.y : 0.0f;
        odc.IdealMaxPos.y = ImMax(odc.IdealMaxPos.y, content_y + bar - t->UserOuterSize.y);
        odc.CursorMaxPos.y = ImMax(old_max_y, ImMin(t->OuterRect.Max.y, content_y + bar));
    }
    else
        odc.CursorMaxPos.y = ImMax(old_max_y, t->OuterRect.Max.y);

    if (t->IsSettingsDirty)
        save_settings(t);
    t->IsInitializing = false;
    g.CurrentTable = TableOfWindow(outer);
}

//------------------------------------------------------- the older columns

struct ImGuiOldColumns
{
    struct Column { float Offset = 0.0f, OffsetBefore = 0.0f; ImRect ClipRect; };   // Offset: 0..1 of the width, Before: as the drag began

    ImGuiID  ID = 0;
    bool     HasBorders = true, IsResized = false;
    int      Current = 0, Count = 1;
    float    MinX = 0.0f, MaxX = 0.0f, LineMinY = 0.0f, LineMaxY = 0.0f;
    float    HostCursorPosY = 0.0f, HostCursorMaxPosX = 0.0f;
    ImRect   HostClipRect, HostParentWorkRect, ClipBeforeBackground;
    ImVector<Column> Columns;                    // one more than there are, for the right edge
    ImDrawListSplitter Splitter;

    float offset(int n) const { return ImLerp(MinX, MaxX, Columns[n].Offset); }
};
typedef ImGuiOldColumns OldColumns;

void ImGui::ColumnsForget(ImGuiWindow* window)
{
    window->ColumnsStorage.clear_delete();
}

static void set_column_offset(OldColumns* c, int n, float offset)
{
    // the ones after it keep their width
    const float least = GImGui->Style.ColumnsMinSpacing;
    const bool has_next = n < c->Count - 1;
    float width = 0.0f;
    if (has_next)
        width = (c->IsResized ? c->Columns[n + 1].OffsetBefore - c->Columns[n].OffsetBefore : c->Columns[n + 1].Offset - c->Columns[n].Offset) * (c->MaxX - c->MinX);
    offset = ImMin(offset, c->MaxX - least * (c->Count - n));
    c->Columns[n].Offset = (offset - c->MinX) / (c->MaxX - c->MinX);
    if (has_next)
        set_column_offset(c, n + 1, offset + ImMax(least, width));
}

static void columns_at(ImGuiWindow* w, OldColumns* c)
{
    const float x1 = c->offset(c->Current), x2 = c->offset(c->Current + 1);
    ImGui::PushItemWidth((x2 - x1) * 0.65f);
    w->DC.CursorPos.x = IM_TRUNC(w->Pos.x + w->DC.Indent + w->DC.ColumnsOffset);
    w->WorkRect.Max.x = w->Pos.x + x2 - GImGui->Style.ItemSpacing.x;
}

static void begin_columns(const char* str_id, int count, bool borders)
{
    using namespace ImGui;
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = GetCurrentWindow();
    PushID(0x11223347 + (str_id ? 0 : count));
    const ImGuiID id = w->GetID(str_id ? str_id : "columns");
    PopID();
    OldColumns* c = NULL;
    for (OldColumns* had : w->ColumnsStorage)
        if (had->ID == id)
            c = had;
    if (!c)
    {
        w->ColumnsStorage.push_back(c = IM_NEW<OldColumns>());
        c->ID = id;
    }
    c->Current = 0;
    c->Count = count;
    c->HasBorders = borders;
    w->DC.CurrentColumns = c;
    c->HostCursorPosY = w->DC.CursorPos.y;
    c->HostCursorMaxPosX = w->DC.CursorMaxPos.x;
    c->HostClipRect = w->ClipRect;
    c->HostParentWorkRect = w->ParentWorkRect;
    w->ParentWorkRect = w->WorkRect;

    const float padding = g.Style.ItemSpacing.x, beyond = ImMax(padding - w->WindowPadding.x, 0.0f);
    const float max_1 = w->WorkRect.Max.x + padding - beyond;
    const float max_2 = w->WorkRect.Max.x + ImTrunc(ImMax(w->WindowPadding.x * 0.5f, w->WindowBorderSize));
    c->MinX = w->DC.Indent - padding + beyond;
    c->MaxX = ImMax(ImMin(max_1, max_2) - w->Pos.x, c->MinX + 1.0f);
    c->LineMinY = c->LineMaxY = w->DC.CursorPos.y;
    if (c->Columns.Size != count + 1)
    {
        c->Columns.resize(0);
        c->Columns.resize(count + 1, OldColumns::Column());
        for (int n = 0; n <= count; n++)
            c->Columns[n].Offset = n / (float)count;
    }
    for (int n = 0; n < count; n++)
    {
        ImRect& r = c->Columns[n].ClipRect;
        r = ImRect(IM_ROUND(w->Pos.x + c->offset(n)), -FLT_MAX, IM_ROUND(w->Pos.x + c->offset(n + 1) - 1.0f), FLT_MAX);
        r.ClipWithFull(w->ClipRect);
    }
    if (count > 1)
    {
        c->Splitter.Split(w->DrawList, 1 + count);
        c->Splitter.SetCurrentChannel(w->DrawList, 1);
        PushClipRect(c->Columns[0].ClipRect.Min, c->Columns[0].ClipRect.Max, false);
    }
    w->DC.ColumnsOffset = beyond;
    columns_at(w, c);
    w->WorkRect.Max.y = w->ContentRegionRect.Max.y;
}

static void end_columns()
{
    using namespace ImGui;
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = GetCurrentWindow();
    OldColumns* c = w->DC.CurrentColumns;
    PopItemWidth();
    if (c->Count > 1)
    {
        PopClipRect();
        c->Splitter.Merge(w->DrawList);
    }
    c->LineMaxY = ImMax(c->LineMaxY, w->DC.CursorPos.y);
    w->DC.CursorPos.y = c->LineMaxY;
    w->DC.CursorMaxPos.x = c->HostCursorMaxPosX;

    int dragged = -1;
    if (c->HasBorders && !w->SkipItems)
    {
        const float y1 = ImMax(c->HostCursorPosY, w->ClipRect.Min.y), y2 = ImMin(w->DC.CursorPos.y, w->ClipRect.Max.y);
        for (int n = 1; n < c->Count; n++)
        {
            const float x = w->Pos.x + c->offset(n);
            const ImRect r(x - ResizeHalfWidth, y1, x + ResizeHalfWidth, y2);
            const ImGuiID id = c->ID + (ImGuiID)n;
            if (!ItemAdd(r, id, NULL, ImGuiItemFlags_NoNav))
                continue;
            bool hovered = false, held = false;
            ButtonBehavior(r, id, &hovered, &held);
            if (hovered || held)
                SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (held)
                dragged = n;
            const float xi = IM_TRUNC(x);
            w->DrawList->AddLine(ImVec2(xi, y1 + 1.0f), ImVec2(xi, y2), GetColorU32(held ? ImGuiCol_SeparatorActive : hovered ? ImGuiCol_SeparatorHovered : ImGuiCol_Separator));
        }
    }
    if (dragged != -1)
    {
        if (!c->IsResized)
            for (OldColumns::Column& column : c->Columns)
                column.OffsetBefore = column.Offset;
        c->IsResized = true;
        const float x = g.IO.MousePos.x - g.ActiveIdClickOffset.x + ResizeHalfWidth - w->Pos.x;
        set_column_offset(c, dragged, ImMax(x, c->offset(dragged - 1) + g.Style.ColumnsMinSpacing));
    }
    c->IsResized = dragged != -1;

    w->WorkRect = w->ParentWorkRect;
    w->ParentWorkRect = c->HostParentWorkRect;
    w->DC.CurrentColumns = NULL;
    w->DC.ColumnsOffset = 0.0f;
    w->DC.CursorPos.x = IM_TRUNC(w->Pos.x + w->DC.Indent);
}

void ImGui::Columns(int count, const char* id, bool borders)
{
    OldColumns* c = GetCurrentWindow()->DC.CurrentColumns;
    if (c && c->Count == count && c->HasBorders == borders)
        return;
    if (c)
        end_columns();
    if (count > 1)
        begin_columns(id, count, borders);
}

void ImGui::NextColumn()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* w = GetCurrentWindow();
    OldColumns* c = w->DC.CurrentColumns;
    if (w->SkipItems || !c)
        return;
    c->Current = (c->Current + 1) % c->Count;
    PopItemWidth();
    SetWindowClipRectBeforeSetChannel(w, c->Columns[c->Current].ClipRect);
    c->Splitter.SetCurrentChannel(w->DrawList, c->Current + 1);

    c->LineMaxY = ImMax(c->LineMaxY, w->DC.CursorPos.y);
    const float padding = g.Style.ItemSpacing.x;
    if (c->Current > 0)
        w->DC.ColumnsOffset = c->offset(c->Current) - w->DC.Indent + padding;
    else
    {
        w->DC.ColumnsOffset = ImMax(padding - w->WindowPadding.x, 0.0f);
        w->DC.IsSameLine = false;
        c->LineMinY = c->LineMaxY;
    }
    w->DC.CursorPos.y = c->LineMinY;
    w->DC.CurrLineSize = ImVec2(0.0f, 0.0f);
    w->DC.CurrLineTextBaseOffset = 0.0f;
    columns_at(w, c);
}

float ImGui::GetColumnWidth(int n)
{
    const OldColumns* c = GImGui->CurrentWindow->DC.CurrentColumns;
    if (!c)
        return GetContentRegionAvail().x;
    if (n < 0)
        n = c->Current;
    return (c->Columns[n + 1].Offset - c->Columns[n].Offset) * (c->MaxX - c->MinX);
}

void ImGui::SetColumnWidth(int n, float width)
{
    OldColumns* c = GImGui->CurrentWindow->DC.CurrentColumns;
    if (!c)
        return;
    if (n < 0)
        n = c->Current;
    set_column_offset(c, n + 1, c->offset(n) + width);
}

void ImGui::PushColumnsBackground()
{
    ImGuiWindow* w = GImGui->CurrentWindow;
    OldColumns* c = w->DC.CurrentColumns;
    if (!c || c->Count == 1)
        return;
    c->ClipBeforeBackground = w->ClipRect;
    SetWindowClipRectBeforeSetChannel(w, c->HostClipRect);
    c->Splitter.SetCurrentChannel(w->DrawList, 0);
}

void ImGui::PopColumnsBackground()
{
    ImGuiWindow* w = GImGui->CurrentWindow;
    OldColumns* c = w->DC.CurrentColumns;
    if (!c || c->Count == 1)
        return;
    SetWindowClipRectBeforeSetChannel(w, c->ClipBeforeBackground);
    c->Splitter.SetCurrentChannel(w->DrawList, c->Current + 1);
}

//------------------------------------------------------- long lists

// The first step draws one row to know its height, then those in view and those asked for.
// StepNo: 0 nothing yet, 1 the first row was drawn, 2 the ranges are known

void ImGuiListClipper::Begin(int items_count, float items_height)
{
    Ctx = GImGui;
    ImGui::TableEndRow(NULL);
    StartPosY = Ctx->CurrentWindow->DC.CursorPos.y;
    ItemsHeight = items_height;
    ItemsCount = items_count;
    DisplayStart = -1;
    DisplayEnd = 0;
    StepNo = RangeCount = RangeNo = 0;
    Include = ImVec2(-1, -1);
}

void ImGuiListClipper::IncludeItemsByIndex(int begin, int end)
{
    if (begin >= end)
        return;
    const bool first = Include.x < 0.0f;
    Include = ImVec2(first ? (float)begin : ImMin(Include.x, (float)begin), ImMax(Include.y, (float)end));
}

// as if all rows before it had been drawn
void ImGuiListClipper::SeekCursorForItem(int i)
{
    ImGuiWindow* w = Ctx->CurrentWindow;
    const float spacing = Ctx->Style.ItemSpacing.y;
    const float y = (float)((double)StartPosY + (double)i * ItemsHeight), skipped = y - w->DC.CursorPos.y;
    w->DC.CursorPos.y = y;
    w->DC.CursorMaxPos.y = ImMax(w->DC.CursorMaxPos.y, y - spacing);
    w->DC.CursorPosPrevLine.y = y - ItemsHeight;
    w->DC.PrevLineSize.y = ItemsHeight - spacing;
    if (ImGuiOldColumns* c = w->DC.CurrentColumns)
        c->LineMinY = y;
    if (ImGuiTable* t = Ctx->CurrentTable)
    {
        ImGui::TableEndRow(t);
        t->RowY2 = w->DC.CursorPos.y = y;
        t->RowColorCounter += (int)(skipped / ItemsHeight + 0.5f);
    }
}

static ImGuiID clipper_id(ImGuiWindow* w) { return ImHashStr("##ListClipper", 0, w->IDStack.back()); }

void ImGuiListClipper::End()
{
    if (ItemsCount < 0)
        return;
    ImGuiContext& g = *Ctx;
    ImGuiWindow* w = g.CurrentWindow;
    if (ItemsCount < INT_MAX && DisplayStart >= 0 && ItemsHeight > 0.0f)
    {
        // the row the keyboard is on is drawn next time too, wherever the list is scrolled to
        int row = -1;
        if (g.NavId != 0)
            for (int i = g.NavItems.Size - 1; i >= 0 && row == -1; i--)
                if (g.NavItems[i].ID == g.NavId && g.NavItems[i].Window == w)
                    row = (int)ImFloor((g.NavItems[i].Rect.GetCenter().y - StartPosY) / ItemsHeight);
        const bool in_list = row >= 0 && row < ItemsCount;
        if (in_list || w->StateStorage.GetInt(clipper_id(w)) != 0)
            w->StateStorage.SetInt(clipper_id(w), in_list ? row + 1 : 0);
        SeekCursorForItem(ItemsCount);
    }
    ItemsCount = -1;
}

bool ImGuiListClipper::Step()
{
    if (ItemsCount < 0)
        return false;
    ImGuiContext& g = *Ctx;
    ImGuiWindow* w = g.CurrentWindow;
    ImGui::TableEndRow(NULL);
    if (ItemsCount == 0 || (g.CurrentTable ? g.CurrentTable->HostSkipItems : w->SkipItems))
    {
        End();
        return false;
    }

    if (StepNo == 0)
    {
        StartPosY = w->DC.CursorPos.y;
        if (ItemsHeight <= 0.0f)
        {
            DisplayStart = 0;
            DisplayEnd = 1;
            StepNo = 1;
            return true;
        }
    }
    if (StepNo == 1)
    {
        ItemsHeight = w->DC.CursorPos.y - StartPosY;
        if (ImFabs(w->DC.CursorPos.y) >= 8388608.0f)            // too far down for a float to tell
            ItemsHeight = w->DC.PrevLineSize.y + g.Style.ItemSpacing.y;
        if (ItemsHeight <= 0.0f)
        {
            End();
            return false;
        }
    }
    const int drawn = DisplayEnd;
    if (StepNo < 2)
    {
        StepNo = 2;
        auto add = [&](int from, int to)
        {
            from = ImClamp(from, drawn, ItemsCount - 1);
            to = ImClamp(to, from + 1, ItemsCount);
            Ranges[RangeCount++] = ImVec2((float)from, (float)to);
        };
        // with the keyboard one more on each side, to go to
        const int more = g.NavId != 0 && g.NavWindow && g.NavWindow->RootWindow == w->RootWindow ? 1 : 0;
        const double top = ((double)w->ClipRect.Min.y - w->DC.CursorPos.y) / ItemsHeight, bottom = ((double)w->ClipRect.Max.y - w->DC.CursorPos.y) / ItemsHeight;
        add(drawn + (int)top - more, drawn + (int)(bottom + 0.999999f) + more);
        if (Include.x >= 0.0f)
            add((int)Include.x, (int)Include.y);
        const int row = g.NavId != 0 ? w->StateStorage.GetInt(clipper_id(w)) : 0;
        if (row > 0 && row <= ItemsCount)
            add(row - 1, row);

        // in order, those that touch are one
        for (int i = 1; i < RangeCount; i++)
            for (int k = i; k > 0 && Ranges[k].x < Ranges[k - 1].x; k--)
                ImSwap(Ranges[k], Ranges[k - 1]);
        int n = 0;
        for (int i = 1; i < RangeCount; i++)
            if (Ranges[i].x <= Ranges[n].y)
                Ranges[n].y = ImMax(Ranges[n].y, Ranges[i].y);
            else
                Ranges[++n] = Ranges[i];
        RangeCount = n + 1;
    }

    while (RangeNo < RangeCount)
    {
        const ImVec2 r = Ranges[RangeNo++];
        DisplayStart = ImMax((int)r.x, drawn);
        DisplayEnd = ImMin((int)r.y, ItemsCount);
        if (DisplayStart >= DisplayEnd)
        {
            DisplayEnd = drawn;
            continue;
        }
        if (DisplayStart > drawn)
            SeekCursorForItem(DisplayStart);
        return true;
    }
    End();
    return false;
}

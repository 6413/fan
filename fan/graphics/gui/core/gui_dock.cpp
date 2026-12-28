// Docking: windows as tabs of one another, side by side with splitters between, and all of it in the settings file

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

namespace ImGui
{
    // gui_tabs.cpp
    ImGuiTabBar* TabBarCreate();
    void TabBarCloseTab(ImGuiTabBar* bar, ImGuiTabItem* tab);
    void TabItemLabel(ImDrawList* list, const ImRect& bb, ImGuiTabItemFlags flags, ImVec2 padding, const char* label, ImGuiID tab_id, ImGuiID close_id, bool visible, bool* closed, bool* clipped);
    // gui_core.cpp
    void RenderWindowOuterBorders(ImGuiWindow* window);

    void DockUndockRequested();
    bool DockWindowHole(ImGuiWindow* window, const ImVec2& pos);
    // the docks saved for windows that were not opened yet are known to gui_core.cpp only
    void (*DockRenameSaved)(ImGuiID from, ImGuiID to) = NULL;
    int  (*DockCountSaved)(ImGuiID id) = NULL;
}

enum { ChannelBack, ChannelFront };                        // of a host's draw list
static const char* PayloadWindow = "_IMWINDOW";
// kept per window for its tab, in the order of DockTabColors
static const ImGuiCol TabColors[8] = { ImGuiCol_Text, ImGuiCol_TabHovered, ImGuiCol_Tab, ImGuiCol_TabSelected, ImGuiCol_TabSelectedOverline, ImGuiCol_TabDimmed, ImGuiCol_TabDimmedSelected, ImGuiCol_TabDimmedSelectedOverline };

// who says where a node is: itself, or its window
enum class Place { Auto, Node, Window };

// what only this file needs of a node. Every node is made here
struct Node : ImGuiDockNode
{
    using ImGuiDockNode::ImGuiDockNode;
    ImGuiDockNodeFlags FlagsOfWindows = 0;
    Place   PosBy = Place::Node, SizeBy = Place::Node;
    Node*   OnlyWithWindows = NULL;                        // root: the single node that has windows
    int     WithWindows = 0;
    ImGuiID LastFocusedId = 0;                             // root
    ImU32   BackColor = 0;
    int     BackFrame = -1;
    bool    HasCentralBelow = false, HasCloseButton = false, HasMenuButton = false;
    bool    KeepSizeOnce = false, WantMouseMove = false, CheckHiddenBar = false, WaitsForSize = false;

    Node* Child(int i) const { return (Node*)ChildNodes[i]; }
    Node* Parent() const { return (Node*)ParentNode; }
    Node* Top() { return (Node*)Root(); }
    void  Merge() { MergedFlags = SharedFlags | LocalFlags | FlagsOfWindows; }
    void  SetLocal(ImGuiDockNodeFlags flags) { LocalFlags = flags; Merge(); }
    bool  HasBar() const { return TabBar && !IsHiddenTabBar() && !IsNoTabBar(); }
};

struct Request
{
    bool         Dock = false;
    ImGuiWindow* Target = NULL;
    ImGuiWindow* Payload = NULL;                           // or the window to take out
    Node*        TargetNode = NULL;                        // or the node to take out
    ImGuiDir     Split = ImGuiDir_None;
    float        Ratio = 0.5f;
};
struct SavedNode
{
    ImGuiID ID = 0, Parent = 0, Window = 0, Selected = 0;
    int     Axis = ImGuiAxis_None, Depth = 0, Pos[2] = {}, Size[2] = {}, SizeRef[2] = {};
    ImGuiDockNodeFlags Flags = 0;
};
struct Hole { ImGuiWindow* Window; ImRect Rect; int Frame; };

static ImVector<Request>   Requests;
static ImVector<SavedNode> Saved;
static ImVector<Hole>      Holes;
static ImGuiStorage        FirstConds;                     // by window: may still be docked once by the program

static void UpdateNode(Node* node);
static void MergeChildren(Node* parent, Node* lead);
static void ClearNodes(bool forget);
static bool DockingOn() { return (GImGui->IO.ConfigFlags & ImGuiConfigFlags_DockingEnable) != 0; }

//------------------------------------------------------- nodes

ImGuiDockNode* ImGui::DockFindNode(ImGuiID id)
{
    if (id != 0)
        for (ImGuiDockNode* node : GImGui->DockNodes)
            if (node->ID == id)
                return node;
    return NULL;
}
static Node* Find(ImGuiID id) { return (Node*)ImGui::DockFindNode(id); }

static ImGuiID FreeNodeID()
{
    ImGuiID id = 1;
    while (Find(id))
        id++;
    return id;
}

// kept in order of the ids, the file is the same every time
static Node* AddNode(ImGuiID id = 0)
{
    ImVector<ImGuiDockNode*>& nodes = GImGui->DockNodes;
    Node* node = IM_NEW<Node>(id ? id : FreeNodeID());
    int at = 0;
    while (at < nodes.Size && nodes[at]->ID < node->ID)
        at++;
    nodes.insert(nodes.Data + at, node);
    return node;
}

static void RemoveTabBar(Node* node)
{
    if (node->TabBar == NULL)
        return;
    ImGuiContext& g = *GImGui;
    if (g.CurrentTabBar == node->TabBar)
        g.CurrentTabBar = NULL;
    IM_DELETE(node->TabBar);
    node->TabBar = NULL;
}

static void DeleteNode(Node* node)
{
    for (Request& r : Requests)
        if (r.TargetNode == node)
            r = Request();
    for (ImGuiDockNode* other : GImGui->DockNodes)
        if (((Node*)other)->OnlyWithWindows == node)
            ((Node*)other)->OnlyWithWindows = NULL;
    RemoveTabBar(node);
    GImGui->DockNodes.find_erase(node);
    IM_DELETE(node);
}

// its sibling takes the parent's place
static void RemoveNode(Node* node)
{
    if (node->HostWindow)
        node->HostWindow->DockNodeAsHost = NULL;
    if (Node* parent = node->Parent())
        MergeChildren(parent, parent->Child(parent->Child(0) == node ? 1 : 0));
    else
        DeleteNode(node);
}

static void RenameNode(ImGuiID from, ImGuiID to)
{
    for (ImGuiWindow* window : GImGui->Windows)
        if (window->DockId == from && window->DockNode == NULL)
            window->DockId = to;
    if (ImGui::DockRenameSaved)
        ImGui::DockRenameSaved(from, to);
}

static void UpdateVisible(Node* node)
{
    node->IsVisible = (node->ParentNode ? node->IsCentralNode() : node->IsDockSpace()) || node->Windows.Size > 0
        || (node->Child(0) && node->Child(0)->IsVisible) || (node->Child(1) && node->Child(1)->IsVisible);
}

static void MarkCentral(Node* root)
{
    for (Node* n = (Node*)root->CentralNode; n; n = n->Parent())
        n->HasCentralBelow = true;
}
static void ClearCentral(Node* node)
{
    node->HasCentralBelow = false;
    for (int i = 0; i < 2; i++)
        if (node->Child(i))
            ClearCentral(node->Child(i));
}

static void SetParent(ImGuiWindow* window, ImGuiWindowFlags flags, ImGuiWindow* parent)
{
    window->ParentWindow = parent;
    window->RootWindow = window->RootWindowPopupTree = window->RootWindowDockTree = window->RootWindowForTitleBarHighlight = window;
    if (parent == NULL)
        return;
    if ((flags & ImGuiWindowFlags_ChildWindow) && !(flags & ImGuiWindowFlags_Tooltip))
    {
        window->RootWindowDockTree = parent->RootWindowDockTree;
        if (!window->DockIsActive && !(parent->Flags & ImGuiWindowFlags_DockNodeHost))
            window->RootWindow = parent->RootWindow;
    }
    if (flags & ImGuiWindowFlags_Popup)
        window->RootWindowPopupTree = parent->RootWindowPopupTree;
    if (!(flags & ImGuiWindowFlags_Modal) && (flags & (ImGuiWindowFlags_ChildWindow | ImGuiWindowFlags_Popup)))
        window->RootWindowForTitleBarHighlight = parent->RootWindowForTitleBarHighlight;
}

static void Orphan(ImGuiWindow* window)
{
    window->Flags &= ~ImGuiWindowFlags_ChildWindow;
    if (window->ParentWindow)
        window->ParentWindow->DC.ChildWindows.find_erase(window);
    SetParent(window, window->Flags, NULL);
}

// not seen until the host is there
static void HideForHost(ImGuiWindow* window)
{
    window->Hidden = true;
    window->HiddenFramesCanSkipItems = window->Active ? 1 : 2;
}

static void RemoveWindow(Node* node, ImGuiWindow* window, ImGuiID keep_id)
{
    window->DockNode = NULL;
    window->DockIsActive = window->DockTabWantClose = false;
    window->DockId = keep_id;
    Orphan(window);
    node->Windows.find_erase(window);
    if (node->VisibleWindow == window)
        node->VisibleWindow = NULL;
    node->CheckHiddenBar = true;
    if (node->TabBar)
    {
        ImGui::TabBarRemoveTab(node->TabBar, window->TabId);
        if (node->Windows.Size < (node->IsCentralNode() ? 1 : 2))
            RemoveTabBar(node);
    }
    if (node->Windows.Size == 0 && !node->IsCentralNode() && !node->IsDockSpace() && window->DockId != node->ID)
    {
        RemoveNode(node);
        return;
    }
    if (node->Windows.Size == 1 && !node->IsCentralNode() && node->HostWindow)
        node->Windows[0]->Collapsed = node->HostWindow->Collapsed;
    UpdateVisible(node);
}

static void AddWindow(Node* node, ImGuiWindow* window, bool add_tab)
{
    if (window->DockNode)
        RemoveWindow((Node*)window->DockNode, window, 0);
    if (node->HostWindow == NULL && node->Windows.Size == 1 && !node->Windows[0]->WasActive)
        HideForHost(node->Windows[0]);
    node->Windows.push_back(window);
    node->CheckHiddenBar = true;
    window->DockNode = node;
    window->DockId = node->ID;
    window->DockIsActive = node->Windows.Size > 1;
    window->DockTabWantClose = false;

    // the first window gives the new host its place
    if (node->HostWindow == NULL && node->IsFloatingNode())
    {
        if (node->PosBy == Place::Auto)  node->PosBy = Place::Window;
        if (node->SizeBy == Place::Auto) node->SizeBy = Place::Window;
    }
    if (add_tab)
    {
        if (node->TabBar == NULL)
        {
            node->TabBar = ImGui::TabBarCreate();
            node->TabBar->SelectedTabId = node->TabBar->NextSelectedTabId = node->SelectedTabId;
            for (int i = 0; i < node->Windows.Size - 1; i++)
                ImGui::TabBarAddTab(node->TabBar, 0, node->Windows[i]);
        }
        ImGui::TabBarAddTab(node->TabBar, ImGuiTabItemFlags_Unsorted, window);
    }
    UpdateVisible(node);
    if (node->HostWindow)
        SetParent(window, window->Flags | ImGuiWindowFlags_ChildWindow, node->HostWindow);
}

static void MoveWindows(Node* to, Node* from)
{
    const bool move_bar = from->TabBar && to->TabBar == NULL;
    if (move_bar)
    {
        to->TabBar = from->TabBar;
        from->TabBar = NULL;
    }
    for (ImGuiWindow* window : from->Windows)
    {
        window->DockNode = NULL;
        window->DockIsActive = false;
        AddWindow(to, window, !move_bar);
    }
    from->Windows.clear();
    if (from->TabBar)
    {
        if (to->TabBar)
            to->TabBar->SelectedTabId = from->TabBar->SelectedTabId;
        RemoveTabBar(from);
    }
}

static void MoveChildren(Node* to, Node* from)
{
    for (int i = 0; i < 2; i++)
    {
        to->ChildNodes[i] = from->ChildNodes[i];
        if (to->ChildNodes[i])
            to->ChildNodes[i]->ParentNode = to;
        from->ChildNodes[i] = NULL;
    }
    to->SplitAxis = from->SplitAxis;
    to->SizeRef = from->SizeRef;
}

static void DrawnBy(Node* node, ImGuiWindow* host)
{
    if (node->HostWindow && node->HostWindow != host && node->HostWindow->DockNodeAsHost == node)
        node->HostWindow->DockNodeAsHost = NULL;
    host->DockNodeAsHost = node;
    node->HostWindow = host;
}

// a single window needs no host around it
static void HideHost(Node* node)
{
    if (node->HostWindow)
    {
        if (node->HostWindow->DockNodeAsHost == node)
            node->HostWindow->DockNodeAsHost = NULL;
        node->HostWindow = NULL;
    }
    if (node->Windows.Size == 1)
    {
        node->VisibleWindow = node->Windows[0];
        node->Windows[0]->DockIsActive = false;
    }
    RemoveTabBar(node);
}

//------------------------------------------------------- two in one

static bool IsBelow(ImGuiDockNode* node, ImGuiDockNode* top)
{
    for (; node; node = node->ParentNode)
        if (node == top)
            return true;
    return false;
}

// shares out the size. With only: that hidden node gets the place it would have, the others stay
static void SetPosSize(Node* node, ImVec2 pos, ImVec2 size, Node* only = NULL)
{
    if (only == NULL || only == node)
    {
        node->Pos = pos;
        node->Size = size;
    }
    if (node->IsLeafNode())
        return;
    const ImGuiStyle& style = GImGui->Style;
    Node* c[2] = { node->Child(0), node->Child(1) };
    const bool toward[2] = { only && IsBelow(only, c[0]), only && IsBelow(only, c[1]) };
    ImVec2 p[2] = { pos, pos }, s[2] = { size, size };
    if ((c[0]->IsVisible || toward[0]) && (c[1]->IsVisible || toward[1]))
    {
        const int a = node->SplitAxis;
        const float room = ImMax(size[a] - style.DockingSeparatorSize, 0.0f);
        const float least = ImTrunc(ImMin(room, style.WindowMinSize[a] * 2.0f) * 0.5f);
        if (c[0]->KeepSizeOnce != c[1]->KeepSizeOnce)
        {
            // a splitter of another node moved: only the side it touches changes
            const int k = c[0]->KeepSizeOnce ? 0 : 1;
            s[k][a] = c[k]->SizeRef[a] = ImMin(room - 1.0f, c[k]->Size[a]);
            s[k ^ 1][a] = c[k ^ 1]->SizeRef[a] = room - s[k][a];
        }
        else if (c[0]->KeepSizeOnce)
        {
            s[0][a] = c[0]->SizeRef[a] = ImTrunc(room * (s[0][a] / (s[0][a] + s[1][a])));
            s[1][a] = c[1]->SizeRef[a] = room - s[0][a];
        }
        else if (c[0]->SizeRef[a] != 0.0f && c[1]->HasCentralBelow)
        {
            // the central node takes what the program's window grows
            s[0][a] = ImMin(room - least, c[0]->SizeRef[a]);
            s[1][a] = room - s[0][a];
        }
        else if (c[1]->SizeRef[a] != 0.0f && c[0]->HasCentralBelow)
        {
            s[1][a] = ImMin(room - least, c[1]->SizeRef[a]);
            s[0][a] = room - s[1][a];
        }
        else
        {
            const float sum = c[0]->SizeRef[a] + c[1]->SizeRef[a];
            s[0][a] = ImMax(least, ImTrunc(room * (sum > 0.0f ? c[0]->SizeRef[a] / sum : 0.5f) + 0.5f));
            s[1][a] = room - s[0][a];
        }
        p[1][a] += style.DockingSeparatorSize + s[0][a];
    }
    if (only == NULL)
        c[0]->KeepSizeOnce = c[1]->KeepSizeOnce = false;
    for (int i = 0; i < 2; i++)
        if (only ? toward[i] : c[i]->IsVisible)
            SetPosSize(c[i], p[i], s[i], only);
}

// old: the child that gets what was here. added: a node for the other, or a new one
static void Split(Node* parent, ImGuiAxis axis, int old, float ratio, Node* added)
{
    const ImGuiStyle& style = GImGui->Style;
    Node* c[2];
    for (int i = 0; i < 2; i++)
        c[i] = added && old != i ? added : AddNode();
    Node* heir = c[old];
    MoveChildren(heir, parent);
    for (int i = 0; i < 2; i++)
    {
        c[i]->ParentNode = parent;
        parent->ChildNodes[i] = c[i];
    }
    heir->VisibleWindow = parent->VisibleWindow;
    parent->VisibleWindow = NULL;
    parent->SplitAxis = axis;
    parent->PosBy = parent->SizeBy = Place::Node;

    const float room = ImMax(parent->Size[axis] - style.DockingSeparatorSize, style.WindowMinSize[axis] * 2.0f);
    c[0]->SizeRef = c[1]->SizeRef = parent->Size;
    c[0]->SizeRef[axis] = ImTrunc(room * ratio);
    c[1]->SizeRef[axis] = ImTrunc(room - c[0]->SizeRef[axis]);
    MoveWindows(heir, parent);
    RenameNode(parent->ID, heir->ID);
    ClearCentral(parent->Top());
    MarkCentral(parent->Top());
    SetPosSize(parent, parent->Pos, parent->Size);

    c[0]->SharedFlags = c[1]->SharedFlags = parent->SharedFlags & ImGuiDockNodeFlags_SharedFlagsInheritMask_;
    heir->LocalFlags = parent->LocalFlags & ImGuiDockNodeFlags_LocalFlagsTransferMask_;
    parent->LocalFlags &= ~ImGuiDockNodeFlags_LocalFlagsTransferMask_;
    c[0]->Merge();
    c[1]->Merge();
    parent->Merge();
    if (heir->IsCentralNode())
        parent->Top()->CentralNode = heir;
}

static void MergeChildren(Node* parent, Node* lead)
{
    Node* c[2] = { parent->Child(0), parent->Child(1) };
    const ImVec2 size_ref = parent->SizeRef;
    MoveChildren(parent, lead);
    // a lead that was split gave its children away, itself it is one of the two
    ImGuiDockNodeFlags flags = 0, of_windows = 0;
    for (Node* child : c)
        if (child)
        {
            MoveWindows(parent, child);
            RenameNode(child->ID, parent->ID);
            flags |= child->LocalFlags & ImGuiDockNodeFlags_LocalFlagsTransferMask_;
            of_windows |= child->FlagsOfWindows;
        }
    for (ImGuiWindow* window : parent->Windows)
    {
        ImGui::SetWindowPos(window, parent->Pos, ImGuiCond_Always);
        ImGui::SetWindowSize(window, parent->Size, ImGuiCond_Always);
    }
    parent->PosBy = parent->SizeBy = Place::Auto;
    parent->VisibleWindow = lead->VisibleWindow;
    parent->SizeRef = size_ref;
    parent->LocalFlags = (parent->LocalFlags & ~ImGuiDockNodeFlags_LocalFlagsTransferMask_) | flags;
    parent->FlagsOfWindows = of_windows;
    parent->Merge();
    for (Node* child : c)
        if (child)
        {
            if (parent->Top()->CentralNode == child)
                parent->Top()->CentralNode = parent;
            DeleteNode(child);
        }
}

// the nodes that lie along a splitter, on one side of it
static void FindTouching(Node* node, int axis, int side, ImVector<Node*>* out)
{
    if (node->IsLeafNode())
    {
        out->push_back(node);
        return;
    }
    for (int i = 0; i < 2; i++)
        if (node->Child(i)->IsVisible && (node->SplitAxis != axis || side == i || !node->Child(i ^ 1)->IsVisible))
            FindTouching(node->Child(i), axis, side, out);
}

static void UpdateSplitters(Node* node)
{
    if (node->IsLeafNode())
        return;
    ImGuiContext& g = *GImGui;
    Node* c[2] = { node->Child(0), node->Child(1) };
    if (c[0]->IsVisible && c[1]->IsVisible)
    {
        const int a = node->SplitAxis;
        ImRect bb(c[0]->Pos, c[1]->Pos);
        bb.Min[a] += c[0]->Size[a];
        bb.Max[a ^ 1] += c[1]->Size[a ^ 1];
        const ImGuiDockNodeFlags fixed = ImGuiDockNodeFlags_NoResize | (a == ImGuiAxis_X ? ImGuiDockNodeFlags_NoResizeX : ImGuiDockNodeFlags_NoResizeY);
        if ((c[0]->MergedFlags | c[1]->MergedFlags) & fixed)
            g.CurrentWindow->DrawList->AddRectFilled(bb.Min, bb.Max, ImGui::GetColorU32(ImGuiCol_Separator), g.Style.FrameRounding);
        else
        {
            ImGui::PushID((int)node->ID);
            const ImGuiID id = ImGui::GetID("##Splitter");
            const float least = g.Style.WindowMinSize[a];
            float limit[2] = { c[0]->Pos[a] + least, c[1]->Pos[a] + c[1]->Size[a] - least };
            ImVector<Node*> touching[2];
            if (g.ActiveId == id)
            {
                // none along it gets too small
                FindTouching(c[0], a, 1, &touching[0]);
                FindTouching(c[1], a, 0, &touching[1]);
                for (Node* n : touching[0]) limit[0] = ImMax(limit[0], n->Rect().Min[a] + least);
                for (Node* n : touching[1]) limit[1] = ImMin(limit[1], n->Rect().Max[a] - least);
            }
            float size0 = c[0]->Size[a], size1 = c[1]->Size[a];
            const float min0 = limit[0] - c[0]->Pos[a], min1 = c[1]->Pos[a] + c[1]->Size[a] - limit[1];
            if (ImGui::SplitterBehavior(bb, id, (ImGuiAxis)a, &size0, &size1, min0, min1, WindowsHoverPadding, 0.04f, ImGui::GetColorU32(ImGuiCol_WindowBg)) && touching[0].Size > 0 && touching[1].Size > 0)
            {
                c[0]->Size[a] = c[0]->SizeRef[a] = size0;
                c[1]->Pos[a] -= size1 - c[1]->Size[a];
                c[1]->Size[a] = c[1]->SizeRef[a] = size1;
                // splits of the same direction further in: the far part keeps its size
                for (int side = 0; side < 2; side++)
                    for (Node* n : touching[side])
                        for (; n->ParentNode != node; n = n->Parent())
                            if (n->ParentNode->SplitAxis == a)
                                n->Parent()->Child(side)->KeepSizeOnce = true;
                SetPosSize(c[0], c[0]->Pos, c[0]->Size);
                SetPosSize(c[1], c[1]->Pos, c[1]->Size);
                ImGui::MarkIniSettingsDirty();
            }
            ImGui::PopID();
        }
    }
    for (Node* child : c)
        if (child->IsVisible)
            UpdateSplitters(child);
}

static Node* FirstLeaf(Node* node) { while (!node->IsLeafNode()) node = node->Child(0); return node; }

static Node* VisibleAt(Node* node, ImVec2 pos)
{
    if (!node->IsVisible || !node->Rect().Contains(pos))
        return NULL;
    if (!node->IsLeafNode())
        for (int i = 0; i < 2; i++)
            if (Node* hit = VisibleAt(node->Child(i), pos))
                return hit;
    return node;
}

//------------------------------------------------------- in and out

static ImVec2 FitUndocked(ImVec2 size) { return ImMin(size, ImTrunc(GImGui->MainViewport.WorkSize * 0.90f)); }

static void UndockWindow(ImGuiWindow* window, bool forget = true)
{
    if (window->DockNode)
        RemoveWindow((Node*)window->DockNode, window, forget ? 0 : window->DockId);
    else if (forget)
        window->DockId = 0;
    window->Collapsed = false;
    window->DockIsActive = window->DockNodeIsVisible = window->DockTabIsVisible = false;
    window->Size = window->SizeFull = FitUndocked(window->SizeFull);
    ImGui::MarkIniSettingsDirty();
}

static void UndockNode(Node* node)
{
    if (node->Windows.Size == 0)
        return;
    if (node->IsRootNode() || node->IsCentralNode())
    {
        // these stay, the windows leave
        Node* fresh = AddNode();
        fresh->Pos = node->Pos;
        fresh->Size = node->Size;
        fresh->SizeRef = node->SizeRef;
        MoveWindows(fresh, node);
        RenameNode(node->ID, fresh->ID);
        node = fresh;
    }
    else
    {
        Node* parent = node->Parent();
        const int at = parent->Child(0) == node ? 0 : 1;
        parent->ChildNodes[at] = NULL;
        node->ParentNode = NULL;
        MergeChildren(parent, parent->Child(at ^ 1));
    }
    for (ImGuiWindow* window : node->Windows)
        Orphan(window);
    node->PosBy = node->SizeBy = Place::Node;
    node->Size = FitUndocked(node->Size);
    node->WantMouseMove = true;
    ImGui::MarkIniSettingsDirty();
}

static void DockNow(const Request& r)
{
    ImGuiWindow* payload = r.Payload;
    ImGuiWindow* target = r.Target;
    Node* node = r.TargetNode;
    if (payload == NULL || (node == NULL && target == NULL))
        return;

    // a lone window, or a host with its nodes
    Node* from = (Node*)payload->DockNodeAsHost;
    payload->DockNodeAsHost = NULL;
    ImGuiID select = 0;
    if (from == NULL)
        select = payload->TabId;
    else if (from->IsLeafNode() && from->TabBar)
        select = from->TabBar->NextSelectedTabId ? from->TabBar->NextSelectedTabId : from->TabBar->SelectedTabId;

    if (node == NULL)
    {
        // onto a window that floats
        node = AddNode();
        node->Pos = target->Pos;
        node->Size = target->Size;
        if (target->DockNodeAsHost == NULL)
        {
            AddWindow(node, target, true);
            node->TabBar->Tabs[0].Flags &= ~ImGuiTabItemFlags_Unsorted;
            target->DockIsActive = true;
        }
    }
    if (r.Split != ImGuiDir_None)
    {
        const ImGuiAxis axis = r.Split == ImGuiDir_Left || r.Split == ImGuiDir_Right ? ImGuiAxis_X : ImGuiAxis_Y;
        const int old = r.Split == ImGuiDir_Left || r.Split == ImGuiDir_Up ? 1 : 0;
        Split(node, axis, old, r.Ratio, from);
        Node* fresh = node->Child(old ^ 1);
        fresh->HostWindow = node->HostWindow;
        node = fresh;
    }
    node->SetLocal(node->LocalFlags & ~ImGuiDockNodeFlags_HiddenTabBar);

    if (node == from)
        node->CheckHiddenBar = true;
    else
    {
        if (node->Windows.Size > 0 && node->TabBar == NULL)
        {
            node->TabBar = ImGui::TabBarCreate();
            for (ImGuiWindow* window : node->Windows)
                ImGui::TabBarAddTab(node->TabBar, 0, window);
        }
        if (from == NULL)
        {
            const ImGuiID old_id = payload->DockId;
            node->VisibleWindow = payload;
            AddWindow(node, payload, true);
            if (old_id != 0)
                RenameNode(old_id, node->ID);
        }
        else
        {
            if (from->IsSplitNode())
            {
                // the whole tree moves in. Windows here join its only node that has some
                if (node->Windows.Size > 0 && from->OnlyWithWindows)
                {
                    Node* visible = from->OnlyWithWindows;
                    MoveWindows(visible, node);
                    RenameNode(node->ID, visible->ID);
                }
                if (node->IsCentralNode())
                {
                    Node* central = Find(from->LastFocusedId);
                    if (central == NULL || !IsBelow(central, from))
                        central = FirstLeaf(from);
                    central->SetLocal(central->LocalFlags | ImGuiDockNodeFlags_CentralNode);
                    node->SetLocal(node->LocalFlags & ~ImGuiDockNodeFlags_CentralNode);
                    node->Top()->CentralNode = central;
                }
                MoveChildren(node, from);
            }
            else
            {
                const ImGuiID old_id = from->ID;
                MoveWindows(node, from);
                RenameNode(old_id, node->ID);
            }
            RemoveNode(from);
        }
    }
    if (node->TabBar)
        node->TabBar->NextSelectedTabId = select;
    ImGui::MarkIniSettingsDirty();
}

// from gui_tabs.cpp: the tab was pulled away from its bar
void DockQueueUndockWindow(ImGuiWindow* window)
{
    Request r;
    r.Payload = window;
    Requests.push_back(r);
}

void ImGui::DockUndockRequested()
{
    if (!DockingOn())
        return;
    // by index: one can take away nodes the later ones name
    for (int i = 0; i < Requests.Size; i++)
    {
        const Request r = Requests[i];
        if (r.Dock)
            continue;
        Requests[i] = Request();
        if (r.Payload)
            UndockWindow(r.Payload);
        else if (r.TargetNode)
            UndockNode(r.TargetNode);
    }
}

void ImGui::StartMouseMovingWindowOrNode(ImGuiWindow* window, ImGuiDockNode* base, bool undock)
{
    ImGuiContext& g = *GImGui;
    Node* node = (Node*)base;
    // not the only one of its host, that one moves as a whole
    bool take_out = false;
    if (undock && node && node->VisibleWindow && !(node->VisibleWindow->Flags & ImGuiWindowFlags_NoMove) && !(node->MergedFlags & ImGuiDockNodeFlags_NoUndocking))
        take_out = node->Top()->OnlyWithWindows != node || node->Top()->CentralNode != NULL;
    const bool dragging = IsMouseDragging(0);
    if (take_out)
    {
        if (dragging)
        {
            Request r;
            r.TargetNode = node;
            Requests.push_back(r);
        }
    }
    else if ((IsMouseClicked(0) || dragging) && g.MovingWindow != window)
        StartMouseMovingWindow(window);
}

static void MoveWithMouse(Node* node, ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    ImGui::StartMouseMovingWindow(window);
    g.ActiveIdClickOffset = g.IO.MouseClickedPos[0] - node->Pos;
    g.MovingWindow = window;
    node->WantMouseMove = false;
}

//------------------------------------------------------- the bar of a node

static void BarLayout(const ImVec2& pos, float width, bool close, bool menu, ImRect* title, ImRect* tabs, ImVec2* menu_pos, ImVec2* close_pos)
{
    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const float size = g.FontSize, gap = style.ItemInnerSpacing.x, in = style.WindowBorderSize + style.FramePadding.x;
    ImRect r(pos.x, pos.y, pos.x + width, pos.y + size + style.FramePadding.y * 2.0f);
    *title = r;
    r.Min.x += in;
    r.Max.x -= in;
    const float y = r.Min.y + style.FramePadding.y;
    *menu_pos = ImVec2(r.Min.x, y);
    if (close)
    {
        *close_pos = ImVec2(r.Max.x - size, y);
        r.Max.x -= size + gap;
    }
    if (menu && style.WindowMenuButtonPosition == ImGuiDir_Left)
        r.Min.x += size + gap;
    else if (menu && style.WindowMenuButtonPosition == ImGuiDir_Right)
    {
        *menu_pos = ImVec2(r.Max.x - size, y);
        r.Max.x -= size + gap;
    }
    *tabs = r;
}

static ImDrawFlags RoundAsIn(const ImRect& r, const ImRect& outer)
{
    const float near_ = GImGui->Style.DockingSeparatorSize;
    const bool l = r.Min.x <= outer.Min.x + near_, rt = r.Max.x >= outer.Max.x - near_, t = r.Min.y <= outer.Min.y + near_, b = r.Max.y >= outer.Max.y - near_;
    return ImDrawFlags_RoundCornersNone | (t && l ? ImDrawFlags_RoundCornersTopLeft : 0) | (t && rt ? ImDrawFlags_RoundCornersTopRight : 0)
        | (b && l ? ImDrawFlags_RoundCornersBottomLeft : 0) | (b && rt ? ImDrawFlags_RoundCornersBottomRight : 0);
}

static bool IsHighlighted(Node* node, Node* root)
{
    ImGuiContext& g = *GImGui;
    if (g.NavWindow == NULL || root->LastFocusedId != node->ID)
        return false;
    ImGuiWindow* window = g.NavWindow->RootWindow;
    while (window->Flags & ImGuiWindowFlags_ChildMenu)
        window = window->ParentWindow->RootWindow;
    // through docks inside docked windows
    for (ImGuiDockNode* n = window->DockNodeAsHost ? window->DockNodeAsHost : window->DockNode; n; n = n->HostWindow ? n->HostWindow->RootWindow->DockNode : NULL)
        if ((n = n->Root()) == root)
            return true;
    return false;
}

static void WindowMenu(Node* node)
{
    ImGuiTabBar* bar = node->TabBar;
    const bool left = GImGui->Style.WindowMenuButtonPosition == ImGuiDir_Left;
    ImGui::SetNextWindowPos(node->Pos + ImVec2(left ? 0.0f : node->Size.x, ImGui::GetFrameHeight()), ImGuiCond_Always, ImVec2(left ? 0.0f : 1.0f, 0.0f));
    if (!ImGui::BeginPopup("#WindowMenu"))
        return;
    node->IsFocused = true;
    if (bar->Tabs.Size == 1)
    {
        if (ImGui::MenuItem("Hide tab bar###HideTabBar", NULL, node->IsHiddenTabBar()))
            node->WantHiddenTabBarToggle = true;
    }
    else
        for (ImGuiTabItem& tab : bar->Tabs)
        {
            if (tab.Flags & ImGuiTabItemFlags_Button)
                continue;
            if (ImGui::Selectable(ImGui::TabBarGetTabName(bar, &tab), tab.ID == bar->SelectedTabId))
                bar->NextSelectedTabId = tab.ID;
            ImGui::SameLine();
            ImGui::Text("   ");
        }
    ImGui::EndPopup();
}

static void UpdateTabBar(Node* node, ImGuiWindow* host)
{
    ImGuiContext& g = *GImGui;
    ImGuiStyle& style = g.Style;
    const bool was_active = node->LastFrameActive + 1 == g.FrameCount;
    const bool closed_all = node->WantCloseAll && was_active;
    const ImGuiID closed_one = was_active ? node->WantCloseTabId : 0;
    node->WantCloseAll = false;
    node->WantCloseTabId = 0;
    Node* root = node->Top();
    bool focused = IsHighlighted(node, root);
    node->IsFocused = focused;

    if (node->IsHiddenTabBar() || node->IsNoTabBar())
    {
        node->VisibleWindow = node->Windows[0];
        if (focused || root->VisibleWindow == NULL)
            root->VisibleWindow = node->VisibleWindow;
        if (node->TabBar)
            node->TabBar->VisibleTabId = node->VisibleWindow->TabId;
        return;
    }

    // a collapsed host still draws its bar
    const bool old_skip = host->SkipItems, dock_space = node->IsDockSpace();
    if (!dock_space)
    {
        host->SkipItems = false;
        host->DC.MenuLayer = true;
    }
    ImGui::PushOverrideID(node->ID);
    const bool fresh = node->TabBar == NULL;
    if (fresh)
        node->TabBar = ImGui::TabBarCreate();
    ImGuiTabBar* bar = node->TabBar;
    ImGuiID focus_tab = 0;

    const bool menu = !(node->MergedFlags & ImGuiDockNodeFlags_NoWindowMenuButton) && style.WindowMenuButtonPosition != ImGuiDir_None;
    if (menu && ImGui::IsPopupOpen("#WindowMenu"))
    {
        const ImGuiID before = bar->NextSelectedTabId;
        WindowMenu(node);
        if (bar->NextSelectedTabId != 0 && bar->NextSelectedTabId != before)
            focus_tab = bar->NextSelectedTabId;
        focused |= node->IsFocused;
    }

    ImRect title, tabs;
    ImVec2 menu_pos, close_pos;
    BarLayout(node->Pos, node->Size.x, node->HasCloseButton, node->HasMenuButton, &title, &tabs, &menu_pos, &close_pos);
    const int old_count = bar->Tabs.Size;
    for (ImGuiWindow* window : node->Windows)
        if (ImGui::TabBarFindTabByID(bar, window->TabId) == NULL)
            ImGui::TabBarAddTab(bar, ImGuiTabItemFlags_Unsorted, window);

    host->DrawList->AddRectFilled(title.Min, title.Max, ImGui::GetColorU32(host->Collapsed ? ImGuiCol_TitleBgCollapsed : focused ? ImGuiCol_TitleBgActive : ImGuiCol_TitleBg), host->WindowRounding, RoundAsIn(title, host->Rect()));
    if (menu)
    {
        if (ImGui::CollapseButton(host->GetID("#COLLAPSE"), menu_pos, node))
            ImGui::OpenPopup("#WindowMenu");
        if (ImGui::IsItemActive())
            focus_tab = bar->SelectedTabId;
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_DelayNormal) && g.HoveredIdTimer > 0.5f)
            ImGui::SetTooltip("%s", "Click and drag to move or undock whole node.");
    }

    // new ones go to the place they had last time
    int first_new = bar->Tabs.Size;
    while (first_new > 0 && (bar->Tabs[first_new - 1].Flags & ImGuiTabItemFlags_Unsorted))
        bar->Tabs[--first_new].Flags &= ~ImGuiTabItemFlags_Unsorted;
    std::stable_sort(bar->Tabs.begin() + first_new, bar->Tabs.end(), [](const ImGuiTabItem& a, const ImGuiTabItem& b)
    {
        return (a.Window->DockOrder == -1 ? INT_MAX : a.Window->DockOrder) < (b.Window->DockOrder == -1 ? INT_MAX : b.Window->DockOrder);
    });
    if (g.NavWindow && g.NavWindow->RootWindow->DockNode == node)
        bar->SelectedTabId = g.NavWindow->RootWindow->TabId;
    if (fresh && ImGui::TabBarFindTabByID(bar, node->SelectedTabId))
        bar->SelectedTabId = bar->NextSelectedTabId = node->SelectedTabId;
    else if (bar->Tabs.Size > old_count)
        bar->SelectedTabId = bar->NextSelectedTabId = bar->Tabs.back().Window->TabId;

    ImGuiTabBarFlags flags = ImGuiTabBarFlags_Reorderable | ImGuiTabBarFlags_AutoSelectNewTabs | ImGuiTabBarFlags_SaveSettings | ImGuiTabBarFlags_DockNode | ImGuiTabBarFlags_DrawSelectedOverline;
    if (!host->Collapsed && focused)
        flags |= ImGuiTabBarFlags_IsFocused;
    bar->ID = ImGui::GetID("#TabBar");
    bar->SeparatorMinX = node->Pos.x + host->WindowBorderSize;
    bar->SeparatorMaxX = node->Pos.x + node->Size.x - host->WindowBorderSize;
    ImGui::BeginTabBarEx(bar, tabs, flags);

    // each tab in its window's own colours
    ImVec4 old_colors[8];
    for (int i = 0; i < 8; i++)
        old_colors[i] = style.Colors[TabColors[i]];
    node->VisibleWindow = NULL;
    for (ImGuiWindow* window : node->Windows)
    {
        const bool unsaved = (window->Flags & ImGuiWindowFlags_UnsavedDocument) != 0;
        if ((closed_all || closed_one == window->TabId) && window->HasCloseButton && !unsaved)
            continue;
        if (window->LastFrameActive + 1 < g.FrameCount && was_active)
            continue;
        for (int i = 0; i < 8; i++)
            style.Colors[TabColors[i]] = ImGui::ColorConvertU32ToFloat4(window->DockTabColors[i]);
        bool open = true;
        ImGui::TabItemEx(bar, window->Name, window->HasCloseButton ? &open : NULL, window->WindowClass.TabItemFlagsOverrideSet | (unsaved ? ImGuiTabItemFlags_UnsavedDocument : 0), window);
        if (!open)
            node->WantCloseTabId = window->TabId;
        if (bar->VisibleTabId == window->TabId)
            node->VisibleWindow = window;
        window->DockTabItemRect = g.LastItemData.Rect;
    }
    for (int i = 0; i < 8; i++)
        style.Colors[TabColors[i]] = old_colors[i];
    if (node->VisibleWindow && (focused || root->VisibleWindow == NULL))
        root->VisibleWindow = node->VisibleWindow;

    // closes all. Dim while the shown one can not be closed
    if (node->HasCloseButton)
    {
        const bool enabled = node->VisibleWindow && node->VisibleWindow->HasCloseButton;
        if (!enabled)
        {
            ImGui::PushItemFlag(ImGuiItemFlags_Disabled, true);
            ImGui::PushStyleColor(ImGuiCol_Text, style.Colors[ImGuiCol_Text] * ImVec4(1.0f, 1.0f, 1.0f, 0.4f));
        }
        if (ImGui::CloseButton(host->GetID("#CLOSE"), close_pos))
        {
            node->WantCloseAll = true;
            for (ImGuiTabItem& tab : bar->Tabs)
                ImGui::TabBarCloseTab(bar, &tab);
        }
        if (!enabled)
        {
            ImGui::PopStyleColor();
            ImGui::PopItemFlag();
        }
    }

    // the empty part of the bar moves all of it
    const ImGuiID title_id = host->GetID("#TITLEBAR");
    if (g.HoveredId == 0 || g.HoveredId == title_id || g.ActiveId == title_id)
    {
        bool held;
        ImGui::KeepAliveID(title_id);
        ImGui::ButtonBehavior(title, title_id, NULL, &held, ImGuiButtonFlags_AllowOverlap);
        if (g.HoveredId == title_id)
            g.LastItemData.ID = title_id;
        if (held)
        {
            if (ImGui::IsMouseClicked(0))
                focus_tab = bar->SelectedTabId;
            if (ImGuiTabItem* tab = ImGui::TabBarFindTabByID(bar, bar->SelectedTabId))
                ImGui::StartMouseMovingWindowOrNode(tab->Window ? tab->Window : node->HostWindow, node, false);
        }
    }
    if (bar->NextSelectedTabId)
        focus_tab = bar->NextSelectedTabId;
    if (ImGuiTabItem* tab = ImGui::TabBarFindTabByID(bar, focus_tab))
        if (tab->Window)
            ImGui::FocusWindow(tab->Window);
    ImGui::EndTabBar();
    ImGui::PopID();
    if (!dock_space)
    {
        host->DC.MenuLayer = false;
        host->SkipItems = old_skip;
    }
}

//------------------------------------------------------- a node each frame

// flags from above, and windows that closed or stopped being drawn leave
static void UpdateFlags(Node* node)
{
    ImGuiContext& g = *GImGui;
    if (node->ParentNode)
        node->SharedFlags = node->ParentNode->SharedFlags & ImGuiDockNodeFlags_SharedFlagsInheritMask_;
    node->HasCentralBelow = false;
    for (int i = 0; i < 2; i++)
        if (node->Child(i))
            UpdateFlags(node->Child(i));

    node->FlagsOfWindows = 0;
    const bool was_active = node->LastFrameActive + 1 == g.FrameCount;
    for (int i = 0; i < node->Windows.Size; i++)
    {
        ImGuiWindow* window = node->Windows[i];
        const bool closed = (node->WantCloseAll || node->WantCloseTabId == window->TabId) && window->HasCloseButton && !(window->Flags & ImGuiWindowFlags_UnsavedDocument);
        if (window->DockTabWantClose || (was_active && (closed || window->LastFrameActive + 1 < g.FrameCount)))
        {
            // it keeps the id and comes back to the same place
            const bool last = node->Windows.Size == 1 && !node->IsCentralNode();
            if (last)
                HideHost(node);
            RemoveWindow(node, window, node->ID);
            if (last)
                return;
            i--;
            continue;
        }
        node->FlagsOfWindows |= window->WindowClass.DockNodeFlagsOverrideSet;
    }
    node->Merge();

    if (node->CheckHiddenBar && node->Windows.Size == 1 && (node->MergedFlags & ImGuiDockNodeFlags_AutoHideTabBar) && !node->IsHiddenTabBar())
        node->WantHiddenTabBarToggle = true;
    node->CheckHiddenBar = false;
    if (node->WantHiddenTabBarToggle && node->VisibleWindow && (node->VisibleWindow->WindowClass.DockNodeFlagsOverrideSet & ImGuiDockNodeFlags_HiddenTabBar))
        node->WantHiddenTabBarToggle = false;
    if (node->Windows.Size > 1)
        node->SetLocal(node->LocalFlags & ~ImGuiDockNodeFlags_HiddenTabBar);
    else if (node->WantHiddenTabBarToggle)
        node->SetLocal(node->LocalFlags ^ ImGuiDockNodeFlags_HiddenTabBar);
    node->WantHiddenTabBarToggle = false;
    UpdateVisible(node);
}

static void FindInfo(Node* node, Node* root, Node** first)
{
    if (node->Windows.Size > 0)
    {
        if (*first == NULL)
            *first = node;
        root->WithWindows++;
    }
    if (node->IsCentralNode())
        root->CentralNode = node;
    for (int i = 0; i < 2; i++)
        if (node->Child(i))
            FindInfo(node->Child(i), root, first);
}

static void UpdateRoot(Node* root)
{
    UpdateFlags(root);
    Node* first = NULL;
    root->WithWindows = 0;
    FindInfo(root, root, &first);
    root->OnlyWithWindows = root->WithWindows == 1 ? first : NULL;
    if (first)
    {
        if (root->LastFocusedId == 0)
            root->LastFocusedId = first->ID;
        root->WindowClass = first->Windows[0]->WindowClass;
        for (int i = 1; i < first->Windows.Size; i++)
            if (!first->Windows[i]->WindowClass.DockingAllowUnclassed)
            {
                root->WindowClass = first->Windows[i]->WindowClass;
                break;
            }
    }
    MarkCentral(root);
}

static bool DropAllowed(ImGuiWindow* host, ImGuiWindow* payload);

// all of it but the central part
static void FillAround(ImDrawList* list, const ImRect& o, const ImRect& in, ImU32 col)
{
    const float x[4] = { o.Min.x, in.Min.x, in.Max.x, o.Max.x }, y[4] = { o.Min.y, in.Min.y, in.Max.y, o.Max.y };
    for (int row = 0; row < 3; row++)
        for (int column = 0; column < 3; column++)
            if ((row != 1 || column != 1) && x[column] < x[column + 1] && y[row] < y[row + 1])
                list->AddRectFilled(ImVec2(x[column], y[row]), ImVec2(x[column + 1], y[row + 1]), col);
}

// nothing is docked in the middle: the mouse goes through to what is behind
static void MakeHole(Node* root, ImGuiWindow* host)
{
    const ImRect all = root->Rect();
    ImRect hole = root->CentralNode->Rect();
    for (int a = 0; a < 2; a++)
    {
        // the splitters around it can still be caught
        if (hole.Min[a] > all.Min[a]) hole.Min[a] += WindowsHoverPadding;
        if (hole.Max[a] < all.Max[a]) hole.Max[a] -= WindowsHoverPadding;
    }
    if (hole.IsInverted())
        return;
    const int frame = GImGui->FrameCount;
    for (int i = Holes.Size - 1; i >= 0; i--)
        if (Holes[i].Window == host || Holes[i].Window == host->ParentWindow || Holes[i].Frame < frame - 1)
            Holes.erase(Holes.Data + i);
    Holes.push_back({ host, hole, frame });
    if (host->ParentWindow)
        Holes.push_back({ host->ParentWindow, hole, frame });
}

bool ImGui::DockWindowHole(ImGuiWindow* window, const ImVec2& pos)
{
    for (const Hole& hole : Holes)
        if (hole.Window == window && hole.Frame >= GImGui->FrameCount - 1 && hole.Rect.Contains(pos))
            return true;
    return false;
}

// a window of its own for a floating node, with no look of its own. Begin without End
static ImGuiWindow* BeginHost(Node* node)
{
    ImGuiWindow* ref = node->Windows.Size > 0 ? node->Windows[0] : NULL;
    if (node->PosBy == Place::Window && ref)
        ImGui::SetNextWindowPos(ref->Pos);
    else if (node->PosBy == Place::Node)
        ImGui::SetNextWindowPos(node->Pos);
    if (node->SizeBy == Place::Window && ref)
    {
        ImGui::SetNextWindowSize(ref->SizeFull);
        ImGui::SetNextWindowCollapsed(ref->Collapsed);
    }
    else if (node->SizeBy == Place::Node)
        ImGui::SetNextWindowSize(node->Size);
    ImGui::SetNextWindowClass(&node->WindowClass);
    ImGui::SetNextWindowBgAlpha(0.0f);

    char name[20];
    ImFormatString(name, sizeof(name), "##DockNode_%02X", node->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin(name, NULL, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_DockNodeHost | ImGuiWindowFlags_NoFocusOnAppearing
        | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);
    ImGui::PopStyleVar();
    ImGuiWindow* host = GImGui->CurrentWindow;
    DrawnBy(node, host);
    host->DC.CursorPos = host->Pos;
    node->Pos = host->Pos;
    node->Size = host->Size;
    if (host->Appearing)
        ImGui::BringWindowToDisplayFront(host);
    return host;
}

static void UpdateNode(Node* node)
{
    ImGuiContext& g = *GImGui;
    const bool root = node->IsRootNode();
    node->LastFrameAlive = g.FrameCount;
    node->CentralNode = NULL;
    node->OnlyWithWindows = NULL;
    if (root)
        UpdateRoot(node);
    if (node->TabBar && node->IsNoTabBar())
        RemoveTabBar(node);

    // floating with one window or none: that window is as if not docked
    if (node->IsFloatingNode() && ((node->Windows.Size <= 1 && node->IsLeafNode() && (node->Windows.Size == 0 || !node->Windows[0]->WindowClass.DockingAlwaysTabBar)) || node->WithWindows == 0))
    {
        if (node->Windows.Size == 1)
        {
            ImGuiWindow* single = node->Windows[0];
            node->Pos = single->Pos;
            node->Size = single->SizeFull;
            node->PosBy = node->SizeBy = Place::Window;
            if (node->HostWindow && g.NavWindow == node->HostWindow)
                ImGui::FocusWindow(single);
        }
        HideHost(node);
        node->WaitsForSize = false;
        node->WantCloseAll = false;
        node->WantCloseTabId = 0;
        node->HasCloseButton = node->HasMenuButton = false;
        node->LastFrameActive = g.FrameCount;
        if (node->WantMouseMove && node->Windows.Size == 1)
            MoveWithMouse(node, node->Windows[0]);
        return;
    }

    // the window still finds its size, the host waits for it
    if (node->IsVisible && node->HostWindow == NULL && node->IsFloatingNode() && node->IsLeafNode())
    {
        ImGuiWindow* ref = node->Windows[0];
        for (ImGuiWindow* window : node->Windows)
            if (node->SelectedTabId != 0 && window->TabId == node->SelectedTabId)
                ref = window;
        if (ref->AutoFitFramesX > 0 || ref->AutoFitFramesY > 0)
        {
            node->WaitsForSize = true;
            return;
        }
    }

    node->HasMenuButton = node->Windows.Size > 0 && !(node->MergedFlags & ImGuiDockNodeFlags_NoWindowMenuButton);
    node->HasCloseButton = false;
    for (ImGuiWindow* window : node->Windows)
    {
        node->HasCloseButton |= window->HasCloseButton;
        // one tab in a dock space is docked too, its Begin says so
        window->DockIsActive = node->Windows.Size > 1;
    }
    if (node->MergedFlags & ImGuiDockNodeFlags_NoCloseButton)
        node->HasCloseButton = false;

    ImGuiWindow* host = NULL;
    bool begun = false;
    if (node->IsDockSpace())
        host = node->HostWindow;
    else
    {
        if (root && node->IsVisible)
        {
            host = BeginHost(node);
            begun = true;
            node->PosBy = node->SizeBy = Place::Auto;
        }
        else if (node->ParentNode)
        {
            node->HostWindow = host = node->ParentNode->HostWindow;
            node->PosBy = node->SizeBy = Place::Auto;
        }
        if (node->WantMouseMove && node->HostWindow)
            MoveWithMouse(node, node->HostWindow);
    }

    // which node had the keyboard last, also when a dock inside it has it now
    if (root)
        for (ImGuiWindow* window = g.NavWindow ? g.NavWindow->RootWindow : NULL; window && window->DockNode; )
        {
            ImGuiDockNode* top = window->DockNode->Root();
            if (top == node)
            {
                node->LastFocusedId = window->DockNode->ID;
                break;
            }
            window = top->HostWindow ? top->HostWindow->RootWindow : NULL;
        }

    const bool see_through = root && host && (node->MergedFlags & ImGuiDockNodeFlags_PassthruCentralNode);
    const bool hole = see_through && node->CentralNode && node->CentralNode->IsEmpty();
    if (hole)
    {
        const ImGuiPayload* drag = ImGui::GetDragDropPayload();
        if (!(drag && drag->IsDataType(PayloadWindow) && DropAllowed(host, *(ImGuiWindow**)drag->Data)))
            MakeHole(node, host);
    }

    if (root && host)
    {
        SetPosSize(node, host->Pos, host->Size);
        ImGui::PushStyleColor(ImGuiCol_Separator, g.Style.Colors[ImGuiCol_Border]);
        ImGui::PushStyleColor(ImGuiCol_SeparatorActive, g.Style.Colors[ImGuiCol_ResizeGripActive]);
        ImGui::PushStyleColor(ImGuiCol_SeparatorHovered, g.Style.Colors[ImGuiCol_ResizeGripHovered]);
        UpdateSplitters(node);
        ImGui::PopStyleColor(3);
    }

    // what is behind
    if (host)
    {
        host->DrawList->ChannelsSetCurrent(ChannelBack);
        if (node->IsEmpty() && node->IsVisible)
        {
            node->BackColor = (node->MergedFlags & ImGuiDockNodeFlags_PassthruCentralNode) ? 0 : ImGui::GetColorU32(ImGuiCol_DockingEmptyBg);
            node->BackFrame = g.FrameCount;
            if (node->BackColor != 0)
                host->DrawList->AddRectFilled(node->Pos, node->Pos + node->Size, node->BackColor);
        }
        if (see_through && node->IsVisible)
        {
            const ImU32 col = ImGui::GetColorU32(ImGuiCol_WindowBg);
            if (hole)
                FillAround(host->DrawList, node->Rect(), node->CentralNode->Rect(), col);
            else
                host->DrawList->AddRectFilled(node->Pos, node->Pos + node->Size, col);
        }
        host->DrawList->ChannelsSetCurrent(ChannelFront);
    }

    if (host && node->Windows.Size > 0)
        UpdateTabBar(node, host);
    else
    {
        node->WantCloseAll = node->IsFocused = false;
        node->WantCloseTabId = 0;
    }
    if (node->TabBar && node->TabBar->SelectedTabId)
        node->SelectedTabId = node->TabBar->SelectedTabId;
    else if (node->Windows.Size > 0)
        node->SelectedTabId = node->Windows[0]->TabId;

    if (host && node->IsVisible && root && (g.MovingWindow == NULL || g.MovingWindow->RootWindowDockTree != host))
        ImGui::DockDropTarget(host);
    node->LastFrameActive = g.FrameCount;
    if (host)
    {
        for (int i = 0; i < 2; i++)
            if (node->Child(i))
                UpdateNode(node->Child(i));
        if (root)
            ImGui::RenderWindowOuterBorders(host);
    }
    if (begun)
        ImGui::End();
}

void ImGui::DockNewFrame()
{
    ImGuiContext& g = *GImGui;
    if (!DockingOn())
    {
        if (g.DockNodes.Size > 0)
            ClearNodes(true);
        Requests.resize(0);
        return;
    }
    DockUndockRequested();
    for (int i = 0; i < Requests.Size; i++)
        if (Requests[i].Dock)
        {
            const Request r = Requests[i];
            Requests[i] = Request();
            DockNow(r);
        }
    Requests.resize(0);

    // by id: a node can go while another is updated
    static ImVector<ImGuiID> floating;
    floating.resize(0);
    for (ImGuiDockNode* node : g.DockNodes)
        if (node->IsFloatingNode())
            floating.push_back(node->ID);
    for (ImGuiID id : floating)
        if (Node* node = Find(id))
            if (node->IsFloatingNode())
                UpdateNode(node);
}

// a node whose window drew nothing this frame keeps the last colour, no blink
void ImGui::DockEndFrame()
{
    ImGuiContext& g = *GImGui;
    for (ImGuiDockNode* base : g.DockNodes)
    {
        Node* node = (Node*)base;
        ImGuiWindow* host = node->HostWindow;
        if (node->LastFrameActive != g.FrameCount || !node->IsVisible || host == NULL || !node->IsLeafNode() || node->BackFrame == g.FrameCount)
            continue;
        const ImRect rect(node->Pos + ImVec2(0.0f, GetFrameHeight()), node->Pos + node->Size);
        host->DrawList->ChannelsSetCurrent(ChannelBack);
        host->DrawList->AddRectFilled(rect.Min, rect.Max, node->BackColor ? node->BackColor : GetColorU32(ImGuiCol_WindowBg), host->WindowRounding, RoundAsIn(rect, host->Rect()));
    }
}

//------------------------------------------------------- windows

static void StoreTabColors(ImGuiWindow* window)
{
    for (int i = 0; i < 8; i++)
        window->DockTabColors[i] = ImGui::ColorConvertFloat4ToU32(GImGui->Style.Colors[TabColors[i]]);
}

bool ImGui::DockWantsOwnTabBar(ImGuiWindow* window)
{
    return window->WindowClass.DockingAlwaysTabBar && !(window->Flags & (ImGuiWindowFlags_ChildWindow | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoDocking));
}

void ImGui::DockSetWindow(ImGuiWindow* window, ImGuiID id, ImGuiCond cond)
{
    // once, unless the settings file knows the window. PosConds says so at its first Begin
    int* left = FirstConds.GetIntRef(window->ID, window->PosConds);
    if (cond == ImGuiCond_Appearing ? !window->Appearing : cond != 0 && cond != ImGuiCond_Always && !(*left & cond))
        return;
    *left &= ~(ImGuiCond_Once | ImGuiCond_FirstUseEver);
    if (window->DockId == id)
        return;
    if (Node* node = Find(id))
        if (node->IsSplitNode())
        {
            Node* root = node->Top();
            id = root->CentralNode ? root->CentralNode->ID : root->LastFocusedId;
            if (window->DockId == id)
                return;
        }
    if (window->DockNode)
        RemoveWindow((Node*)window->DockNode, window, 0);
    window->DockId = id;
}

static Node* BindWindow(ImGuiWindow* window)
{
    Node* node = Find(window->DockId);
    if (node && node->IsSplitNode())
    {
        UndockWindow(window);
        return NULL;
    }
    if (node == NULL)
    {
        node = AddNode(window->DockId);
        node->PosBy = node->SizeBy = Place::Window;
        node->LastFrameAlive = GImGui->FrameCount;
    }
    // hidden until now: find the place it is going to have
    if (!node->IsVisible)
    {
        Node* top = node;
        while (!top->IsVisible && top->ParentNode)
            top = top->Parent();
        ClearCentral(top->Top());
        MarkCentral(top->Top());
        SetPosSize(top, top->Pos, top->Size, node);
    }
    // the others move aside in the next frame
    const bool was_visible = node->IsVisible;
    AddWindow(node, window, true);
    node->IsVisible = was_visible;
    return node;
}

void ImGui::DockBeginWindow(ImGuiWindow* window, bool* p_open)
{
    ImGuiContext& g = *GImGui;
    window->DockIsActive = window->DockNodeIsVisible = window->DockTabIsVisible = false;
    if (DockWantsOwnTabBar(window))
    {
        if (window->DockId == 0)
            window->DockId = FreeNodeID();
    }
    else
    {
        if (window->DockId == 0 && window->DockNode == NULL)
            return;
        // the program puts it somewhere itself
        const ImGuiCond cond = g.NextWindowData.PosCond ? g.NextWindowData.PosCond : ImGuiCond_Always;
        if ((window->Flags & ImGuiWindowFlags_NoDocking) || (g.NextWindowData.HasPos && (window->PosConds & cond)))
        {
            UndockWindow(window);
            return;
        }
    }
    Node* node = (Node*)window->DockNode;
    if (node == NULL)
        node = BindWindow(window);
    if (node == NULL)
        return;

    // its dock space is not drawn any more. Only later in this frame: wait
    if (node->LastFrameAlive < g.FrameCount)
    {
        if (node->Top()->LastFrameAlive < g.FrameCount)
            UndockWindow(window);
        else
            window->DockIsActive = true;
        return;
    }
    StoreTabColors(window);
    if (node->HostWindow == NULL)
    {
        if (node->WaitsForSize)
            window->DockIsActive = true;
        if (node->Windows.Size > 1 && window->Appearing)
            HideForHost(window);
        return;
    }
    node->WaitsForSize = false;
    const bool keep_only = (node->MergedFlags & ImGuiDockNodeFlags_KeepAliveOnly) != 0;
    // the window comes before its dock space
    if (!keep_only && node->HostWindow->LastFrameActive != g.FrameCount)
    {
        UndockWindow(window);
        return;
    }

    SetNextWindowPos(node->Pos);
    SetNextWindowSize(node->Size);
    window->DockIsActive = window->DockNodeIsVisible = true;
    if (keep_only)
        return;
    window->DockTabIsVisible = node->VisibleWindow == window;
    window->Flags |= ImGuiWindowFlags_ChildWindow | ImGuiWindowFlags_NoResize;
    window->ChildFlags |= ImGuiChildFlags_AlwaysUseWindowPadding;
    if (node->IsHiddenTabBar() || node->IsNoTabBar())
        window->Flags |= ImGuiWindowFlags_NoTitleBar;
    else
        window->Flags &= ~ImGuiWindowFlags_NoTitleBar;
    if (node->TabBar && window->WasActive)
    {
        ImGuiTabItem* tab = TabBarFindTabByID(node->TabBar, window->TabId);
        window->DockOrder = tab ? (short)node->TabBar->Tabs.index_from_ptr(tab) : (short)-1;
    }
    if (p_open && (node->WantCloseAll || node->WantCloseTabId == window->TabId))
        *p_open = false;
    window->ChildId = node->HostWindow->GetID(window->Name);
    if (window->DockTabIsVisible)
    {
        // Begin draws it now
        node->BackFrame = g.FrameCount;
        if (!(window->Flags & ImGuiWindowFlags_NoBackground))
            node->BackColor = GetWindowBgColor(window);
    }
}

//------------------------------------------------------- dragging one onto another

struct Preview
{
    Node*    Target = NULL;
    ImVec2   Pos, Size;                                    // where it would be
    bool     Close = false, Menu = false, Allowed = false, Center = false, Sides = false, Exact = false;
    ImGuiDir Dir = ImGuiDir_None;                          // exact: the mouse is on a box
    float    Ratio = 0.0f;
    ImRect   Boxes[5] = { InsideOut(), InsideOut(), InsideOut(), InsideOut(), InsideOut() };   // by direction + 1
    static ImRect InsideOut() { return ImRect(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX); }
};

void ImGui::DockDragWindow(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (g.IO.ConfigDockingWithShift != g.IO.KeyShift)
    {
        if (g.IO.ConfigDockingWithShift && g.MouseStationaryTimer >= 1.0f && g.ActiveId != 0)
            SetTooltip("%s", "Hold SHIFT to enable Docking window.");
        return;
    }
    g.LastItemData.ID = window->MoveId;
    window = window->RootWindowDockTree;
    // by its title. Moved by its middle it does not dock
    const bool by_title = g.IO.ConfigDockingWithShift || ImRect(0, 0, window->SizeFull.x, GetFrameHeight()).Contains(g.ActiveIdClickOffset);
    if (by_title && BeginDragDropSource(ImGuiDragDropFlags_SourceNoPreviewTooltip | ImGuiDragDropFlags_SourceNoHoldToOpenOthers | ImGuiDragDropFlags_PayloadAutoExpire))
    {
        SetDragDropPayload(PayloadWindow, &window, sizeof(window));
        EndDragDropSource();
        StoreTabColors(window);
    }
}

static bool DropAllowedOne(ImGuiWindow* payload, ImGuiWindow* host)
{
    ImGuiContext& g = *GImGui;
    ImGuiDockNode* node = host->DockNodeAsHost;
    // it was drawn before the dock space, it could not stay in it
    if (node && node->IsDockSpace() && payload->LastFrameActive == g.FrameCount)
        return false;
    const ImGuiWindowClass& a = node ? node->WindowClass : host->WindowClass;
    const ImGuiWindowClass& b = payload->WindowClass;
    if (a.ClassId != b.ClassId && !(a.ClassId != 0 && a.DockingAllowUnclassed && b.ClassId == 0) && !(b.ClassId != 0 && b.DockingAllowUnclassed && a.ClassId == 0))
        return false;
    // not out of an open popup
    for (const ImGuiPopupData& popup : g.OpenPopupStack)
        if (popup.Window && ImGui::IsWindowWithinBeginStackOf(payload, popup.Window))
            return false;
    return true;
}

static bool DropAllowed(ImGuiWindow* host, ImGuiWindow* payload)
{
    ImGuiDockNode* node = payload->DockNodeAsHost;
    if (node == NULL)
        return DropAllowedOne(payload, host);
    if (node->IsSplitNode())
        return true;
    for (ImGuiWindow* window : node->Windows)
        if (DropAllowedOne(window, host))
            return true;
    return false;
}

// a box to drop on, and whether the mouse is on it
static bool DropBox(const ImRect& parent, ImGuiDir dir, bool outer, const ImVec2& mouse, ImRect* box)
{
    ImGuiContext& g = *GImGui;
    const float base = ImMin(g.FontSize * 1.5f, ImMax(g.FontSize * 0.5f, ImMin(parent.GetWidth(), parent.GetHeight()) / 8.0f));
    const float w = ImTrunc(outer ? base * 1.50f : base), h = ImTrunc(outer ? base * 0.80f : base * 0.90f);
    const ImVec2 off = outer ? ImTrunc(parent.GetSize() * 0.5f - ImVec2(h, h)) : ImTrunc(ImVec2(w * 2.40f, w * 2.40f));
    const ImVec2 c = ImTrunc(parent.GetCenter());
    ImVec2 at = c, half(w, w);
    if (dir == ImGuiDir_Up || dir == ImGuiDir_Down)
        at.y += dir == ImGuiDir_Up ? -off.y : off.y, half = ImVec2(w, h);
    else if (dir == ImGuiDir_Left || dir == ImGuiDir_Right)
        at.x += dir == ImGuiDir_Left ? -off.x : off.x, half = ImVec2(h, w);
    *box = ImRect(at - half, at + half);
    if (outer)
        return box->Contains(mouse);

    // around the centre the nearest one, there are no gaps between them
    const ImVec2 d = mouse - c;
    const float far2 = ImLengthSqr(d), near_ = w * 1.4f, wide = w * (1.4f + 1.2f);
    if (far2 < near_ * near_)
        return dir == ImGuiDir_None;
    if (far2 < wide * wide)
        return dir == (ImFabs(d.x) > ImFabs(d.y) ? (d.x > 0.0f ? ImGuiDir_Right : ImGuiDir_Left) : (d.y > 0.0f ? ImGuiDir_Down : ImGuiDir_Up));
    ImRect hit = *box;
    hit.Expand(ImTrunc(w * 0.30f));
    return hit.Contains(mouse);
}

static Preview SetupPreview(ImGuiWindow* host, Node* node, ImGuiWindow* payload, bool on_bar, bool outer)
{
    ImGuiContext& g = *GImGui;
    Preview p;
    Node* from = (Node*)payload->DockNodeAsHost;
    Node* rect_of = node && !node->IsVisible ? node->Top() : node;
    const ImGuiDockNodeFlags src = from ? from->MergedFlags : payload->WindowClass.DockNodeFlagsOverrideSet;
    const ImGuiDockNodeFlags dst = node ? node->MergedFlags : host->WindowClass.DockNodeFlagsOverrideSet;
    const bool empty = node && node->IsEmpty(), central = node && node->IsCentralNode();
    p.Center = !outer && !(dst & ImGuiDockNodeFlags_NoDockingOverMe) && !((dst & ImGuiDockNodeFlags_NoDockingOverCentralNode) && central)
        && !(!empty && from && from->IsSplitNode() && from->OnlyWithWindows == NULL)
        && !((src & ImGuiDockNodeFlags_NoDockingOverOther) && !empty) && !((src & ImGuiDockNodeFlags_NoDockingOverEmpty) && empty);
    p.Sides = !(dst & ImGuiDockNodeFlags_NoDockingSplit) && (outer || !(central && node->ParentNode == NULL)) && !(src & ImGuiDockNodeFlags_NoDockingSplitOther);
    p.Close = (node ? node->HasCloseButton : host->HasCloseButton) || payload->HasCloseButton;
    p.Menu = node || !(host->Flags & ImGuiWindowFlags_NoCollapse);
    p.Pos = rect_of ? rect_of->Pos : host->Pos;
    p.Size = rect_of ? rect_of->Size : host->Size;
    p.Target = node;
    if (!host->Collapsed)
        for (int dir = ImGuiDir_None; dir < ImGuiDir_COUNT; dir++)
            if ((dir == ImGuiDir_None ? p.Center : p.Sides) && DropBox(ImRect(p.Pos, p.Pos + p.Size), (ImGuiDir)dir, outer, g.IO.MousePos, &p.Boxes[dir + 1]))
            {
                p.Dir = (ImGuiDir)dir;
                p.Exact = true;
            }
    p.Allowed = (p.Dir != ImGuiDir_None || p.Center) && (on_bar || p.Exact || g.IO.ConfigDockingWithShift);

    if (p.Dir != ImGuiDir_None)
    {
        // the size it has, or half
        const int a = p.Dir == ImGuiDir_Left || p.Dir == ImGuiDir_Right ? 0 : 1;
        const bool after = p.Dir == ImGuiDir_Right || p.Dir == ImGuiDir_Down;
        const float whole = p.Size[a], gap = g.Style.ItemInnerSpacing.x, room = whole - gap, want = payload->Size[a];
        const float size = want > 0.0f && want <= room * 0.5f ? want : IM_TRUNC(room * 0.5f);
        const float ratio = ImSaturate(size / whole);
        if (after)
            p.Pos[a] += IM_TRUNC(room - size) + gap;
        p.Size[a] = size;
        p.Ratio = after ? 1.0f - ratio : ratio;
    }
    return p;
}

static ImVec2 TabSize(ImGuiWindow* window) { return ImGui::TabItemCalcSize(window->Name, window->HasCloseButton || (window->Flags & ImGuiWindowFlags_UnsavedDocument)); }

static void DrawPreview(ImGuiWindow* host, Node* node, ImGuiWindow* payload, const Preview& p)
{
    ImGuiContext& g = *GImGui;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    ImGuiDockNode* from = payload->DockNodeAsHost;
    const float gap = g.Style.ItemInnerSpacing.x;
    const bool with_tabs = from == NULL || from->Windows.Size > 0;
    if (p.Allowed)
    {
        ImRect r(p.Pos, p.Pos + p.Size);
        if (p.Dir == ImGuiDir_None && with_tabs)
            r.Min.y += ImGui::GetFrameHeight();
        list->AddRectFilled(r.Min, r.Max, ImGui::GetColorU32(ImGuiCol_DockingPreview, 0.40f), host->WindowRounding, RoundAsIn(r, host->Rect()));
    }

    // the tabs it would add
    if (p.Allowed && with_tabs && p.Dir == ImGuiDir_None && p.Center)
    {
        ImRect title, bar;
        ImVec2 unused;
        BarLayout(p.Pos, p.Size.x, p.Close, p.Menu, &title, &bar, &unused, &unused);
        ImVec2 pos = bar.Min;
        if (node && node->TabBar)
            pos.x += gap + (node->HasBar() ? node->TabBar->WidthAllTabs : TabSize(node->Windows[0]).x);
        else if (!(host->Flags & ImGuiWindowFlags_DockNodeHost))
            pos.x += gap + TabSize(host).x;
        ImGuiTabBar* tabs = from ? from->TabBar : NULL;
        for (int i = 0; i < (tabs ? tabs->Tabs.Size : 1); i++)
        {
            ImGuiWindow* window = tabs ? tabs->Tabs[i].Window : payload;
            if (window == NULL || !DropAllowedOne(window, host))
                continue;
            const ImVec2 size = TabSize(window);
            const ImRect bb(pos, pos + size);
            pos.x += size.x + gap;
            const ImGuiTabItemFlags flags = (window->Flags & ImGuiWindowFlags_UnsavedDocument) ? ImGuiTabItemFlags_UnsavedDocument : 0;
            const bool clip = !bar.Contains(bb);
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetColorU32(window->DockTabColors[0]));
            if (clip)
                list->PushClipRect(bar.Min, bar.Max);
            ImGui::TabItemBackground(list, bb, flags, ImGui::GetColorU32(window->DockTabColors[3]));
            ImGui::TabItemLabel(list, bb, flags, g.Style.FramePadding, window->Name, 0, 0, false, NULL, NULL);
            if (clip)
                list->PopClipRect();
            ImGui::PopStyleColor();
        }
    }

    const float rounding = ImMax(3.0f, g.Style.FrameRounding);
    const ImU32 lines = ImGui::GetColorU32(ImGuiCol_NavWindowingHighlight, 0.60f);
    for (int dir = ImGuiDir_None; dir < ImGuiDir_COUNT; dir++)
    {
        const ImRect& box = p.Boxes[dir + 1];
        if (!box.IsInverted())
        {
            ImRect in = box;
            in.Expand(-2.0f);
            const ImVec2 c = ImFloor(in.GetCenter());
            list->AddRectFilled(box.Min, box.Max, ImGui::GetColorU32(ImGuiCol_DockingPreview, p.Exact && p.Dir == dir ? 1.00f : 0.70f), rounding);
            list->AddRect(in.Min, in.Max, lines, rounding);
            if (dir == ImGuiDir_Left || dir == ImGuiDir_Right)
                list->AddLine(ImVec2(c.x, in.Min.y), ImVec2(c.x, in.Max.y), lines);
            if (dir == ImGuiDir_Up || dir == ImGuiDir_Down)
                list->AddLine(ImVec2(in.Min.x, c.y), ImVec2(in.Max.x, c.y), lines);
        }
        if (node && (node->MergedFlags & ImGuiDockNodeFlags_NoDockingSplit))
            return;
    }
}

void ImGui::DockDropTarget(ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (!g.DragDropActive || !BeginDragDropTargetCustom(window->Rect(), window->ID))
        return;
    const ImGuiPayload& drag = g.DragDropPayload;
    ImGuiWindow* payload = drag.IsDataType(PayloadWindow) ? *(ImGuiWindow**)drag.Data : NULL;
    if (payload && DropAllowed(window, payload) && AcceptDragDropPayload(PayloadWindow, ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect))
    {
        Node* node = (Node*)window->DockNode;
        const bool host = window->DockNodeAsHost != NULL;
        if (host)
        {
            // an empty dock space, or between its nodes
            node = VisibleAt((Node*)window->DockNodeAsHost, g.IO.MousePos);
            if (node && node->IsDockSpace() && node->IsRootNode())
                node = node->CentralNode && node->IsLeafNode() ? (Node*)node->CentralNode : FirstLeaf(node);
        }
        const ImRect bar = node && node->HasBar() ? node->TabBar->BarRect : ImRect(window->Pos, window->Pos + ImVec2(window->Size.x, GetFrameHeight()));
        const bool on_bar = g.IO.ConfigDockingWithShift || IsMouseHoveringRect(bar.Min, bar.Max);
        if ((drag.IsPreview() || drag.IsDelivery()) && (node || !host))
        {
            // beside this node, or beside all of them at the edges
            Preview inner, outer;
            if (node && (node->ParentNode || node->IsCentralNode() || !node->IsLeafNode()))
                outer = SetupPreview(window, node->Top(), payload, on_bar, true);
            if (node == NULL || node->IsLeafNode())
                inner = SetupPreview(window, node, payload, on_bar, false);
            if (outer.Exact)
                inner.Allowed = false;
            DrawPreview(window, node, payload, inner);
            DrawPreview(window, node, payload, outer);
            const Preview& p = outer.Exact ? outer : inner;
            if (p.Allowed && drag.IsDelivery())
            {
                Request r;
                r.Dock = true;
                r.Target = window;
                r.TargetNode = p.Target;
                r.Payload = payload;
                r.Split = p.Dir;
                r.Ratio = p.Ratio;
                Requests.push_back(r);
            }
        }
    }
    EndDragDropTarget();
}

//------------------------------------------------------- dock space

static void DockSpace(ImGuiID id, ImGuiDockNodeFlags flags, const ImGuiWindowClass* window_class)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (window->SkipItems)
        flags |= ImGuiDockNodeFlags_KeepAliveOnly;
    const bool keep_only = (flags & ImGuiDockNodeFlags_KeepAliveOnly) != 0;
    Node* node = Find(id);
    if (node == NULL)
    {
        node = AddNode(id);
        node->SetLocal(ImGuiDockNodeFlags_CentralNode);
    }
    node->SharedFlags = flags;
    node->WindowClass = window_class ? *window_class : ImGuiWindowClass();
    const bool again = node->LastFrameActive == g.FrameCount;
    node->SetLocal(node->LocalFlags | ImGuiDockNodeFlags_DockSpace);
    if (keep_only)
        node->LastFrameAlive = g.FrameCount;
    if (keep_only || again)
        return;

    const ImVec2 room = ImGui::GetContentRegionAvail(), size(ImMax(room.x, 4.0f), ImMax(room.y, 4.0f));
    node->Pos = window->DC.CursorPos;
    node->Size = node->SizeRef = size;
    ImGui::SetNextWindowPos(node->Pos);
    ImGui::SetNextWindowSize(node->Size);
    char name[256];
    ImFormatString(name, sizeof(name), "%s/DockSpace_%08X", window->Name, id);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::Begin(name, NULL, ImGuiWindowFlags_ChildWindow | ImGuiWindowFlags_DockNodeHost | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse
        | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoBackground);
    ImGui::PopStyleVar();
    ImGuiWindow* host = g.CurrentWindow;
    DrawnBy(node, host);
    host->ChildId = window->GetID(name);
    if (node->IsLeafNode() && !node->IsCentralNode())
        node->SetLocal(node->LocalFlags | ImGuiDockNodeFlags_CentralNode);
    UpdateNode(node);
    ImGui::End();
    ImGui::ItemSize(size);
    ImGui::ItemAdd(ImRect(node->Pos, node->Pos + size), id, NULL, ImGuiItemFlags_NoNav);
    if ((g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HoveredRect) && g.HoveredWindow && ImGui::IsWindowChildOf(g.HoveredWindow, host, false, true))
        g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_HoveredWindow;
}

ImGuiID ImGui::DockSpaceOverViewport(ImGuiID id, const ImGuiViewport* viewport, ImGuiDockNodeFlags flags, const ImGuiWindowClass* window_class)
{
    if (viewport == NULL)
        viewport = GetMainViewport();
    SetNextWindowPos(viewport->WorkPos);
    SetNextWindowSize(viewport->WorkSize);
    ImGuiWindowFlags window_flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;
    if (flags & ImGuiDockNodeFlags_PassthruCentralNode)
        window_flags |= ImGuiWindowFlags_NoBackground;
    if (flags & ImGuiDockNodeFlags_KeepAliveOnly)
        window_flags |= ImGuiWindowFlags_NoMouseInputs;
    char name[32];
    ImFormatString(name, sizeof(name), "WindowOverViewport_%08X", viewport->ID);
    PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    Begin(name, NULL, window_flags);
    PopStyleVar(3);
    if (id == 0)
        id = GetID("DockSpace");
    if (DockingOn())
        DockSpace(id, flags, window_class);
    End();
    return id;
}

//------------------------------------------------------- the settings file

// all nodes go, windows with them
static void ClearNodes(bool forget)
{
    ImGuiContext& g = *GImGui;
    Requests.resize(0);
    Holes.resize(0);
    for (ImGuiWindow* window : g.Windows)
    {
        window->DockNodeAsHost = NULL;
        if (window->DockNode)
        {
            window->DockNode = NULL;
            window->DockIsActive = window->DockNodeIsVisible = window->DockTabIsVisible = window->DockTabWantClose = false;
            Orphan(window);
        }
        if (forget)
            window->DockId = 0;
    }
    while (g.DockNodes.Size > 0)
        DeleteNode((Node*)g.DockNodes.back());
}

static void ClearSaved()
{
    Saved.resize(0);
    ClearNodes(true);
}

static void* OpenSaved(const char* name) { return strcmp(name, "Data") == 0 ? (void*)1 : NULL; }

static void ReadLine(void*, const char* line)
{
    SavedNode n;
    int used = 0, x = 0, y = 0;
    char c = 0;
    const auto skip = [&] { while (ImCharIsBlankA(*line)) line++; };
    skip();
    if (strncmp(line, "DockNode", 8) == 0)
        line += 8;
    else if (strncmp(line, "DockSpace", 9) == 0)
        line += 9, n.Flags |= ImGuiDockNodeFlags_DockSpace;
    else
        return;
    skip();
    if (sscanf(line, "ID=0x%08X%n", &n.ID, &used) != 1)
        return;
    line += used;
    if (sscanf(line, " Parent=0x%08X%n", &n.Parent, &used) == 1) line += used;
    if (sscanf(line, " Window=0x%08X%n", &n.Window, &used) == 1) line += used;
    if (n.Parent == 0)
    {
        if (sscanf(line, " Pos=%i,%i%n", &n.Pos[0], &n.Pos[1], &used) != 2) return;
        line += used;
        if (sscanf(line, " Size=%i,%i%n", &n.Size[0], &n.Size[1], &used) != 2) return;
        line += used;
    }
    else if (sscanf(line, " SizeRef=%i,%i%n", &x, &y, &used) == 2)
        line += used, n.SizeRef[0] = x, n.SizeRef[1] = y;
    if (sscanf(line, " Split=%c%n", &c, &used) == 1)
        line += used, n.Axis = c == 'X' ? ImGuiAxis_X : c == 'Y' ? ImGuiAxis_Y : ImGuiAxis_None;
    static const struct { const char* Format; ImGuiDockNodeFlags Flag; } flags[] = {
        { " NoResize=%d%n", ImGuiDockNodeFlags_NoResize }, { " CentralNode=%d%n", ImGuiDockNodeFlags_CentralNode },
        { " NoTabBar=%d%n", ImGuiDockNodeFlags_NoTabBar }, { " HiddenTabBar=%d%n", ImGuiDockNodeFlags_HiddenTabBar },
        { " NoWindowMenuButton=%d%n", ImGuiDockNodeFlags_NoWindowMenuButton }, { " NoCloseButton=%d%n", ImGuiDockNodeFlags_NoCloseButton } };
    for (const auto& f : flags)
        if (sscanf(line, f.Format, &x, &used) == 1)
        {
            line += used;
            if (x != 0)
                n.Flags |= f.Flag;
        }
    sscanf(line, " Selected=0x%08X", &n.Selected);
    Saved.push_back(n);
}

static SavedNode* FindSaved(ImGuiID id)
{
    for (SavedNode& n : Saved)
        if (n.ID == id && id != 0)
            return &n;
    return NULL;
}

// nodes nothing is in any more. Children come after their parents in the file
static void DropUnused()
{
    struct Use { ImGuiID Root = 0; int Children = 0, Windows = 0, WindowsBelow = 0; };
    ImVector<Use> uses;
    uses.resize(Saved.Size, Use());
    const auto use_of = [&](ImGuiID id) -> Use* { SavedNode* n = FindSaved(id); return n ? &uses[Saved.index_from_ptr(n)] : NULL; };
    for (int i = 0; i < Saved.Size; i++)
    {
        Use* parent = use_of(Saved[i].Parent);
        uses[i].Root = parent ? parent->Root : Saved[i].ID;
        if (parent)
            parent->Children++;
        uses[i].Windows = ImGui::DockCountSaved(Saved[i].ID);
    }
    for (int i = 0; i < Saved.Size; i++)
        if (Use* root = use_of(uses[i].Root))
            root->WindowsBelow += uses[i].Windows;
    ImVector<ImGuiID> gone;
    for (int i = 0; i < Saved.Size; i++)
    {
        const Use& u = uses[i];
        const Use* root = use_of(u.Root);
        if (u.Windows > 1)
            continue;
        const bool alone = Saved[i].Parent == 0 && u.Children == 0;
        if ((alone && (u.Windows == 0 || !(Saved[i].Flags & ImGuiDockNodeFlags_CentralNode))) || root == NULL || root->WindowsBelow == 0)
            gone.push_back(Saved[i].ID);
    }
    for (ImGuiID id : gone)
    {
        FindSaved(id)->ID = 0;
        if (ImGui::DockRenameSaved)
            ImGui::DockRenameSaved(id, 0);
    }
}

static void ApplySaved()
{
    ImGuiContext& g = *GImGui;
    if (g.Windows.Size == 0 && ImGui::DockCountSaved)
        DropUnused();
    for (const SavedNode& n : Saved)
    {
        Node* parent = Find(n.Parent);
        if (n.ID == 0 || Find(n.ID) || (n.Parent != 0 && (parent == NULL || parent->ChildNodes[1])))
            continue;
        Node* node = AddNode(n.ID);
        node->Pos = ImVec2((float)n.Pos[0], (float)n.Pos[1]);
        node->Size = ImVec2((float)n.Size[0], (float)n.Size[1]);
        node->SizeRef = ImVec2((float)n.SizeRef[0], (float)n.SizeRef[1]);
        node->SelectedTabId = n.Selected;
        node->SplitAxis = (ImGuiAxis)n.Axis;
        node->SetLocal(n.Flags & ImGuiDockNodeFlags_SavedFlagsMask_);
        if (parent)
        {
            node->ParentNode = parent;
            parent->ChildNodes[parent->ChildNodes[0] ? 1 : 0] = node;
        }
    }
    // a broken file: one child alone is no split
    for (int i = 0; i < g.DockNodes.Size; i++)
        if (g.DockNodes[i]->ChildNodes[0] && g.DockNodes[i]->ChildNodes[1] == NULL)
        {
            MergeChildren((Node*)g.DockNodes[i], (Node*)g.DockNodes[i]->ChildNodes[0]);
            i = -1;
        }
    // windows already open go in at once, else they would blink
    for (ImGuiWindow* window : g.Windows)
        if (window->DockId != 0 && window->DockNode == NULL && window->LastFrameActive >= g.FrameCount - 1)
            if (Node* node = Find(window->DockId))
                if (node->IsLeafNode())
                    AddWindow(node, window, true);
}

static void SaveNode(Node* node, int depth)
{
    SavedNode n;
    n.ID = node->ID;
    n.Parent = node->ParentNode ? node->ParentNode->ID : 0;
    n.Window = node->IsDockSpace() && node->HostWindow && node->HostWindow->ParentWindow ? node->HostWindow->ParentWindow->ID : 0;
    n.Selected = node->SelectedTabId;
    n.Axis = node->IsSplitNode() ? node->SplitAxis : ImGuiAxis_None;
    n.Depth = depth;
    n.Flags = node->LocalFlags & ImGuiDockNodeFlags_SavedFlagsMask_;
    for (int a = 0; a < 2; a++)
    {
        n.Pos[a] = (int)node->Pos[a];
        n.Size[a] = (int)node->Size[a];
        n.SizeRef[a] = (int)node->SizeRef[a];
    }
    Saved.push_back(n);
    for (int i = 0; i < 2; i++)
        if (node->Child(i))
            SaveNode(node->Child(i), depth + 1);
}

static void WriteSaved(ImVector<char>* out)
{
    if (!DockingOn())
        return;
    Saved.resize(0);
    for (ImGuiDockNode* node : GImGui->DockNodes)
        if (node->IsRootNode())
            SaveNode((Node*)node, 0);
    int deepest = 0;
    for (const SavedNode& n : Saved)
        deepest = ImMax(deepest, n.Depth);
    using ImGui::AppendF;
    AppendF(out, "[Docking][Data]\n");
    for (const SavedNode& n : Saved)
    {
        AppendF(out, "%*s%s%*s", n.Depth * 2, "", (n.Flags & ImGuiDockNodeFlags_DockSpace) ? "DockSpace" : "DockNode ", (deepest - n.Depth) * 2, "");
        AppendF(out, " ID=0x%08X", n.ID);
        if (n.Parent)
            AppendF(out, " Parent=0x%08X SizeRef=%d,%d", n.Parent, n.SizeRef[0], n.SizeRef[1]);
        else
        {
            if (n.Window)
                AppendF(out, " Window=0x%08X", n.Window);
            AppendF(out, " Pos=%d,%d Size=%d,%d", n.Pos[0], n.Pos[1], n.Size[0], n.Size[1]);
        }
        if (n.Axis != ImGuiAxis_None)
            AppendF(out, " Split=%c", n.Axis == ImGuiAxis_X ? 'X' : 'Y');
        if (n.Flags & ImGuiDockNodeFlags_NoResize)           AppendF(out, " NoResize=1");
        if (n.Flags & ImGuiDockNodeFlags_CentralNode)        AppendF(out, " CentralNode=1");
        if (n.Flags & ImGuiDockNodeFlags_NoTabBar)           AppendF(out, " NoTabBar=1");
        if (n.Flags & ImGuiDockNodeFlags_HiddenTabBar)       AppendF(out, " HiddenTabBar=1");
        if (n.Flags & ImGuiDockNodeFlags_NoWindowMenuButton) AppendF(out, " NoWindowMenuButton=1");
        if (n.Flags & ImGuiDockNodeFlags_NoCloseButton)      AppendF(out, " NoCloseButton=1");
        if (n.Selected)
            AppendF(out, " Selected=0x%08X", n.Selected);
        AppendF(out, "\n");
    }
    AppendF(out, "\n");
}

void ImGui::DockStartup()
{
    AddSettingsPart({ "Docking", ClearSaved, OpenSaved, ReadLine, WriteSaved, ApplySaved });
}

void ImGui::DockShutdown()
{
    ClearNodes(false);
    Requests.clear();
    Saved.clear();
    Holes.clear();
    FirstConds.Clear();
}

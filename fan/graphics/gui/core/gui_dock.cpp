// Docking: windows as tabs of one another, side by side with splitters between, and all of it in the settings file

module;

#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  // gui_tabs.cpp
  tab_bar_t* tab_bar_create();
  void tab_bar_close_tab(tab_bar_t* bar, tab_item_t* tab);
  void tab_item_label(draw_list_t* list, const fan::rect_t& bb, tab_item_flags_t flags, fan::vec2 padding, const char* label,
    id_t tab_id, id_t close_id, bool visible, bool* closed, bool* clipped);
  // gui_core.cpp
  void render_window_outer_borders(window_t* window);

  void dock_undock_requested();
  bool dock_window_hole(window_t* window, const fan::vec2& pos);
  // the docks saved for windows that were not opened yet are known to gui_core.cpp only
  void (*dock_rename_saved)(id_t from, id_t to) = NULL;
  int (*dock_count_saved)(id_t id) = NULL;

  enum { channel_back, channel_front }; // of a host's draw list
  static const char* payload_window = "_IMWINDOW";
  // kept per window for its tab, in the order of dock_tab_colors
  static const col_t tab_colors[8] = {col_text, col_tab_hovered, col_tab, col_tab_selected, col_tab_selected_overline,
    col_tab_dimmed, col_tab_dimmed_selected, col_tab_dimmed_selected_overline};

  // who says where a node is: itself, or its window
  enum class place_t { auto_, node_t, window };

  // what only this file needs of a node. Every node is made here
  struct node_t : dock_node_t {
    using dock_node_t::dock_node_t;
    dock_node_flags_t flags_of_windows = 0;
    place_t place_by = place_t::node_t;
    node_t* only_with_windows = NULL; // root: the single node that has windows
    int with_windows = 0;
    id_t last_focused_id = 0; // root
    std::uint32_t back_color = 0;
    int back_frame = -1;
    bool has_central_below = false, has_close_button = false, has_menu_button = false;
    bool keep_size_once = false, want_mouse_move = false, check_hidden_bar = false, waits_for_size = false;

    node_t* child(int i) const { return (node_t*)child_nodes[i]; }
    node_t* parent() const { return (node_t*)parent_node; }
    node_t* top() { return (node_t*)root(); }
    void merge() { merged_flags = shared_flags | local_flags | flags_of_windows; }
    void set_local(dock_node_flags_t flags) {
      local_flags = flags;
      merge();
    }
    bool has_bar() const { return tab_bar && !is_hidden_tab_bar() && !is_no_tab_bar(); }
  };

  struct request_t {
    bool dock = false;
    window_t* target = NULL;
    window_t* payload = NULL; // or the window to take out
    node_t* target_node = NULL; // or the node to take out
    dir_t split = dir_none;
    float ratio = 0.5f;
  };
  struct saved_node_t {
    id_t id = 0, parent = 0, window = 0, selected = 0;
    int axis = axis_none, depth = 0, pos[2] = {}, size[2] = {}, size_ref[2] = {};
    dock_node_flags_t flags = 0;
  };
  struct hole_t {
    window_t* window;
    fan::rect_t rect;
    int frame;
  };

  static vector_t<request_t> requests;
  static vector_t<saved_node_t> saved;
  static vector_t<hole_t> holes;
  static storage_t first_conds; // by window: may still be docked once by the program

  static void update_node(node_t* node);
  static void merge_children(node_t* parent, node_t* lead);
  static void clear_nodes(bool forget);
  static bool docking_on() { return (gui_context->io.ConfigFlags & config_flags_docking_enable) != 0; }

  //------------------------------------------------------- nodes

  dock_node_t* dock_find_node(id_t id) {
    if (id != 0) {
      for (dock_node_t* node : gui_context->dock_nodes) {
        if (node->id == id) { return node; }
      }
    }
    return NULL;
  }
  static node_t* find(id_t id) { return (node_t*)dock_find_node(id); }

  static id_t free_node_id() {
    id_t id = 1;
    while (find(id)) { id++; }
    return id;
  }

  // kept in order of the ids, the file is the same every time
  static node_t* add_node(id_t id = 0) {
    vector_t<dock_node_t*>& nodes = gui_context->dock_nodes;
    node_t* node = new_<node_t>(id ? id : free_node_id());
    int at = 0;
    while (at < nodes.size && nodes[at]->id < node->id) { at++; }
    nodes.insert(nodes.data + at, node);
    return node;
  }

  static void remove_tab_bar(node_t* node) {
    if (node->tab_bar == NULL) { return; }
    context_t& g = *gui_context;
    if (g.current_tab_bar == node->tab_bar) { g.current_tab_bar = NULL; }
    delete_(node->tab_bar);
    node->tab_bar = NULL;
  }

  static void delete_node(node_t* node) {
    for (request_t& r : requests) {
      if (r.target_node == node) { r = request_t(); }
    }
    for (dock_node_t* other : gui_context->dock_nodes) {
      if (((node_t*)other)->only_with_windows == node) { ((node_t*)other)->only_with_windows = NULL; }
    }
    remove_tab_bar(node);
    gui_context->dock_nodes.find_erase(node);
    delete_(node);
  }

  // its sibling takes the parent's place
  static void remove_node(node_t* node) {
    if (node->host_window) { node->host_window->dock_node_as_host = NULL; }
    if (node_t* parent = node->parent()) { merge_children(parent, parent->child(parent->child(0) == node ? 1 : 0)); }
    else { delete_node(node); }
  }

  static void rename_node(id_t from, id_t to) {
    for (window_t* window : gui_context->windows) {
      if (window->dock_id == from && window->dock_node == NULL) { window->dock_id = to; }
    }
    dock_rename_saved(from, to);
  }

  static void update_visible(node_t* node) {
    node->is_visible = (node->parent_node ? node->is_central_node() : node->is_dock_space()) || node->windows.size > 0 ||
                       (node->child(0) && node->child(0)->is_visible) || (node->child(1) && node->child(1)->is_visible);
  }

  static void mark_central(node_t* root) {
    for (node_t* n = (node_t*)root->central_node; n; n = n->parent()) { n->has_central_below = true; }
  }
  static void clear_central(node_t* node) {
    node->has_central_below = false;
    for (int i = 0; i < 2; i++) {
      if (node->child(i)) { clear_central(node->child(i)); }
    }
  }

  static void set_parent(window_t* window, window_flags_t flags, window_t* parent) {
    window->parent_window = parent;
    window->root_window = window->root_window_popup_tree = window->root_window_dock_tree =
      window->root_window_for_title_bar_highlight = window;
    if (parent == NULL) { return; }
    if ((flags & window_flags_child_window) && !(flags & window_flags_tooltip)) {
      window->root_window_dock_tree = parent->root_window_dock_tree;
      if (!window->dock_is_active && !(parent->flags & window_flags_dock_node_host)) {
        window->root_window = parent->root_window;
      }
    }
    if (flags & window_flags_popup) { window->root_window_popup_tree = parent->root_window_popup_tree; }
    if (!(flags & window_flags_modal) && (flags & (window_flags_child_window | window_flags_popup))) {
      window->root_window_for_title_bar_highlight = parent->root_window_for_title_bar_highlight;
    }
  }

  static void orphan(window_t* window) {
    window->flags &= ~window_flags_child_window;
    if (window->parent_window) { window->parent_window->dc.child_windows.find_erase(window); }
    set_parent(window, window->flags, NULL);
  }

  // not seen until the host is there
  static void hide_for_host(window_t* window) {
    window->hidden = true;
    window->hidden_frames_can_skip_items = window->active ? 1 : 2;
  }

  static void remove_window(node_t* node, window_t* window, id_t keep_id) {
    window->dock_node = NULL;
    window->dock_is_active = window->dock_tab_want_close = false;
    window->dock_id = keep_id;
    orphan(window);
    node->windows.find_erase(window);
    if (node->visible_window == window) { node->visible_window = NULL; }
    node->check_hidden_bar = true;
    if (node->tab_bar) {
      tab_bar_remove_tab(node->tab_bar, window->tab_id);
      if (node->windows.size < (node->is_central_node() ? 1 : 2)) { remove_tab_bar(node); }
    }
    if (node->windows.size == 0 && !node->is_central_node() && !node->is_dock_space() && window->dock_id != node->id) {
      remove_node(node);
      return;
    }
    if (node->windows.size == 1 && !node->is_central_node() && node->host_window) {
      node->windows[0]->collapsed = node->host_window->collapsed;
    }
    update_visible(node);
  }

  static void add_window(node_t* node, window_t* window, bool add_tab) {
    if (window->dock_node) { remove_window((node_t*)window->dock_node, window, 0); }
    if (node->host_window == NULL && node->windows.size == 1 && !node->windows[0]->was_active) {
      hide_for_host(node->windows[0]);
    }
    node->windows.push_back(window);
    node->check_hidden_bar = true;
    window->dock_node = node;
    window->dock_id = node->id;
    window->dock_is_active = node->windows.size > 1;
    window->dock_tab_want_close = false;

    // the first window gives the new host its place
    if (node->host_window == NULL && node->is_floating_node()) {
      if (node->place_by == place_t::auto_) { node->place_by = place_t::window; }
    }
    if (add_tab) {
      if (node->tab_bar == NULL) {
        node->tab_bar = tab_bar_create();
        node->tab_bar->selected_tab_id = node->tab_bar->next_selected_tab_id = node->selected_tab_id;
        for (int i = 0; i < node->windows.size - 1; i++) { tab_bar_add_tab(node->tab_bar, 0, node->windows[i]); }
      }
      tab_bar_add_tab(node->tab_bar, tab_item_flags_unsorted, window);
    }
    update_visible(node);
    if (node->host_window) { set_parent(window, window->flags | window_flags_child_window, node->host_window); }
  }

  static void move_windows(node_t* to, node_t* from) {
    const bool move_bar = from->tab_bar && to->tab_bar == NULL;
    if (move_bar) {
      to->tab_bar = from->tab_bar;
      from->tab_bar = NULL;
    }
    for (window_t* window : from->windows) {
      window->dock_node = NULL;
      window->dock_is_active = false;
      add_window(to, window, !move_bar);
    }
    from->windows.clear();
    if (from->tab_bar) {
      if (to->tab_bar) { to->tab_bar->selected_tab_id = from->tab_bar->selected_tab_id; }
      remove_tab_bar(from);
    }
  }

  static void move_children(node_t* to, node_t* from) {
    for (int i = 0; i < 2; i++) {
      to->child_nodes[i] = from->child_nodes[i];
      if (to->child_nodes[i]) { to->child_nodes[i]->parent_node = to; }
      from->child_nodes[i] = NULL;
    }
    to->split_axis = from->split_axis;
    to->size_ref = from->size_ref;
  }

  static void leave_host(node_t* node) {
    if (node->host_window && node->host_window->dock_node_as_host == node) { node->host_window->dock_node_as_host = NULL; }
    node->host_window = NULL;
  }

  static void drawn_by(node_t* node, window_t* host) {
    leave_host(node);
    host->dock_node_as_host = node;
    node->host_window = host;
  }

  // a single window needs no host around it
  static void hide_host(node_t* node) {
    leave_host(node);
    if (node->windows.size == 1) {
      node->visible_window = node->windows[0];
      node->windows[0]->dock_is_active = false;
    }
    remove_tab_bar(node);
  }

  //------------------------------------------------------- two in one

  static bool is_below(dock_node_t* node, dock_node_t* top) {
    for (; node; node = node->parent_node) {
      if (node == top) { return true; }
    }
    return false;
  }

  // shares out the size. With only: that hidden node gets the place it would have, the others stay
  static void set_pos_size(node_t* node, fan::vec2 pos, fan::vec2 size, node_t* only = NULL) {
    if (only == NULL || only == node) {
      node->pos = pos;
      node->size = size;
    }
    if (node->is_leaf_node()) { return; }
    const style_t& style = gui_context->style;
    node_t* c[2] = {node->child(0), node->child(1)};
    const bool toward[2] = {only && is_below(only, c[0]), only && is_below(only, c[1])};
    fan::vec2 p[2] = {pos, pos}, s[2] = {size, size};
    if ((c[0]->is_visible || toward[0]) && (c[1]->is_visible || toward[1])) {
      const int a = node->split_axis;
      const float room = max_of(size[a] - style.DockingSeparatorSize, 0.0f);
      const float least = trunc(min_of(room, style.WindowMinSize[a] * 2.0f) * 0.5f);
      const bool keep[2] = {c[0]->keep_size_once, c[1]->keep_size_once};
      int k = 0; // the one that says its size, the other gets the rest
      float own;
      if (keep[0] != keep[1]) {
        // a splitter of another node moved: only the side it touches changes
        k = keep[0] ? 0 : 1;
        own = min_of(room - 1.0f, c[k]->size[a]);
      }
      else if (keep[0]) { own = trunc(room * 0.5f); }
      else if (c[0]->size_ref[a] != 0.0f && c[1]->has_central_below) {
        // the central node takes what the program's window grows
        own = min_of(room - least, c[0]->size_ref[a]);
      }
      else if (c[1]->size_ref[a] != 0.0f && c[0]->has_central_below) {
        k = 1;
        own = min_of(room - least, c[1]->size_ref[a]);
      }
      else {
        const float sum = c[0]->size_ref[a] + c[1]->size_ref[a];
        own = max_of(least, trunc(room * (sum > 0.0f ? c[0]->size_ref[a] / sum : 0.5f) + 0.5f));
      }
      s[k][a] = own;
      s[k ^ 1][a] = room - own;
      if (keep[0] || keep[1]) { c[0]->size_ref[a] = s[0][a], c[1]->size_ref[a] = s[1][a]; }
      p[1][a] += style.DockingSeparatorSize + s[0][a];
    }
    if (only == NULL) { c[0]->keep_size_once = c[1]->keep_size_once = false; }
    for (int i = 0; i < 2; i++) {
      if (only ? toward[i] : c[i]->is_visible) { set_pos_size(c[i], p[i], s[i], only); }
    }
  }

  // old: the child that gets what was here. added: a node for the other, or a new one
  static void split(node_t* parent, axis_t axis, int old, float ratio, node_t* added) {
    const style_t& style = gui_context->style;
    node_t* c[2];
    for (int i = 0; i < 2; i++) { c[i] = added && old != i ? added : add_node(); }
    node_t* heir = c[old];
    move_children(heir, parent);
    for (int i = 0; i < 2; i++) {
      c[i]->parent_node = parent;
      parent->child_nodes[i] = c[i];
    }
    heir->visible_window = parent->visible_window;
    parent->visible_window = NULL;
    parent->split_axis = axis;
    parent->place_by = place_t::node_t;

    const float room = max_of(parent->size[axis] - style.DockingSeparatorSize, style.WindowMinSize[axis] * 2.0f);
    c[0]->size_ref = c[1]->size_ref = parent->size;
    c[0]->size_ref[axis] = trunc(room * ratio);
    c[1]->size_ref[axis] = trunc(room - c[0]->size_ref[axis]);
    move_windows(heir, parent);
    rename_node(parent->id, heir->id);
    clear_central(parent->top());
    mark_central(parent->top());
    set_pos_size(parent, parent->pos, parent->size);

    c[0]->shared_flags = c[1]->shared_flags = parent->shared_flags & dock_inherit_mask;
    heir->local_flags = parent->local_flags & dock_transfer_mask;
    parent->local_flags &= ~dock_transfer_mask;
    c[0]->merge();
    c[1]->merge();
    parent->merge();
    if (heir->is_central_node()) { parent->top()->central_node = heir; }
  }

  static void merge_children(node_t* parent, node_t* lead) {
    node_t* c[2] = {parent->child(0), parent->child(1)};
    const fan::vec2 size_ref = parent->size_ref;
    move_children(parent, lead);
    // a lead that was split gave its children away, itself it is one of the two
    dock_node_flags_t flags = 0, of_windows = 0;
    for (node_t* child : c) {
      if (child) {
        move_windows(parent, child);
        rename_node(child->id, parent->id);
        flags |= child->local_flags & dock_transfer_mask;
        of_windows |= child->flags_of_windows;
      }
    }
    for (window_t* window : parent->windows) {
      set_window_pos(window, parent->pos, cond_always);
      set_window_size(window, parent->size, cond_always);
    }
    parent->place_by = place_t::auto_;
    parent->visible_window = lead->visible_window;
    parent->size_ref = size_ref;
    parent->local_flags = (parent->local_flags & ~dock_transfer_mask) | flags;
    parent->flags_of_windows = of_windows;
    parent->merge();
    for (node_t* child : c) {
      if (child) {
        if (parent->top()->central_node == child) { parent->top()->central_node = parent; }
        delete_node(child);
      }
    }
  }

  // the nodes that lie along a splitter, on one side of it
  static void find_touching(node_t* node, int axis, int side, vector_t<node_t*>* out) {
    if (node->is_leaf_node()) {
      out->push_back(node);
      return;
    }
    for (int i = 0; i < 2; i++) {
      if (node->child(i)->is_visible && (node->split_axis != axis || side == i || !node->child(i ^ 1)->is_visible)) {
        find_touching(node->child(i), axis, side, out);
      }
    }
  }

  static void update_splitters(node_t* node) {
    if (node->is_leaf_node()) { return; }
    context_t& g = *gui_context;
    node_t* c[2] = {node->child(0), node->child(1)};
    if (c[0]->is_visible && c[1]->is_visible) {
      const int a = node->split_axis;
      fan::rect_t bb(c[0]->pos, c[1]->pos);
      bb.min[a] += c[0]->size[a];
      bb.max[a ^ 1] += c[1]->size[a ^ 1];
      const dock_node_flags_t fixed = dock_node_flags_no_resize | (a == axis_x ? dock_no_resize_x : dock_no_resize_y);
      if ((c[0]->merged_flags | c[1]->merged_flags) & fixed) {
        g.current_window->draw_list->add_rect_filled(bb.min, bb.max, get_color_u32(col_separator), g.style.FrameRounding);
      }
      else {
        push_id((int)node->id);
        const id_t id = get_id("##Splitter");
        const float least = g.style.WindowMinSize[a];
        float limit[2] = {c[0]->pos[a] + least, c[1]->pos[a] + c[1]->size[a] - least};
        vector_t<node_t*> touching[2];
        if (g.active_id == id) {
          // none along it gets too small
          find_touching(c[0], a, 1, &touching[0]);
          find_touching(c[1], a, 0, &touching[1]);
          for (node_t* n : touching[0]) { limit[0] = max_of(limit[0], n->rect().min[a] + least); }
          for (node_t* n : touching[1]) { limit[1] = min_of(limit[1], n->rect().max[a] - least); }
        }
        float size0 = c[0]->size[a], size1 = c[1]->size[a];
        const float min0 = limit[0] - c[0]->pos[a], min1 = c[1]->pos[a] + c[1]->size[a] - limit[1];
        if (splitter_behavior(
              bb, id, (axis_t)a, &size0, &size1, min0, min1, windows_hover_padding, 0.04f, get_color_u32(col_window_bg)) &&
            touching[0].size > 0 && touching[1].size > 0) {
          c[0]->size[a] = c[0]->size_ref[a] = size0;
          c[1]->pos[a] -= size1 - c[1]->size[a];
          c[1]->size[a] = c[1]->size_ref[a] = size1;
          // splits of the same direction further in: the far part keeps its size
          for (int side = 0; side < 2; side++) {
            for (node_t* n : touching[side]) {
              for (; n->parent_node != node; n = n->parent()) {
                if (n->parent_node->split_axis == a) { n->parent()->child(side)->keep_size_once = true; }
              }
            }
          }
          set_pos_size(c[0], c[0]->pos, c[0]->size);
          set_pos_size(c[1], c[1]->pos, c[1]->size);
          mark_ini_settings_dirty();
        }
        pop_id();
      }
    }
    for (node_t* child : c) {
      if (child->is_visible) { update_splitters(child); }
    }
  }

  static node_t* first_leaf(node_t* node) {
    while (!node->is_leaf_node()) { node = node->child(0); }
    return node;
  }

  static node_t* visible_at(node_t* node, fan::vec2 pos) {
    if (!node->is_visible || !node->rect().contains(pos)) { return NULL; }
    if (!node->is_leaf_node()) {
      for (int i = 0; i < 2; i++) {
        if (node_t* hit = visible_at(node->child(i), pos)) { return hit; }
      }
    }
    return node;
  }

  //------------------------------------------------------- in and out

  static fan::vec2 fit_undocked(fan::vec2 size) { return min_of(size, trunc(gui_context->main_viewport.work_size * 0.90f)); }

  static void undock_window(window_t* window, bool forget = true) {
    if (window->dock_node) { remove_window((node_t*)window->dock_node, window, forget ? 0 : window->dock_id); }
    else if (forget) { window->dock_id = 0; }
    window->collapsed = false;
    window->dock_is_active = window->dock_node_is_visible = window->dock_tab_is_visible = false;
    window->size = window->size_full = fit_undocked(window->size_full);
    mark_ini_settings_dirty();
  }

  static void undock_node(node_t* node) {
    if (node->windows.size == 0) { return; }
    if (node->is_root_node() || node->is_central_node()) {
      // these stay, the windows leave
      node_t* fresh = add_node();
      fresh->pos = node->pos;
      fresh->size = node->size;
      fresh->size_ref = node->size_ref;
      move_windows(fresh, node);
      rename_node(node->id, fresh->id);
      node = fresh;
    }
    else {
      node_t* parent = node->parent();
      const int at = parent->child(0) == node ? 0 : 1;
      parent->child_nodes[at] = NULL;
      node->parent_node = NULL;
      merge_children(parent, parent->child(at ^ 1));
    }
    for (window_t* window : node->windows) { orphan(window); }
    node->place_by = place_t::node_t;
    node->size = fit_undocked(node->size);
    node->want_mouse_move = true;
    mark_ini_settings_dirty();
  }

  static void dock_now(const request_t& r) {
    window_t* payload = r.payload;
    window_t* target = r.target;
    node_t* node = r.target_node;
    if (payload == NULL || (node == NULL && target == NULL)) { return; }

    // a lone window, or a host with its nodes
    node_t* from = (node_t*)payload->dock_node_as_host;
    payload->dock_node_as_host = NULL;
    id_t select = 0;
    if (from == NULL) { select = payload->tab_id; }
    else if (from->is_leaf_node() && from->tab_bar) {
      select = from->tab_bar->next_selected_tab_id ? from->tab_bar->next_selected_tab_id : from->tab_bar->selected_tab_id;
    }

    if (node == NULL) {
      // onto a window that floats
      node = add_node();
      node->pos = target->pos;
      node->size = target->size;
      if (target->dock_node_as_host == NULL) {
        add_window(node, target, true);
        node->tab_bar->tabs[0].flags &= ~tab_item_flags_unsorted;
        target->dock_is_active = true;
      }
    }
    if (r.split != dir_none) {
      const axis_t axis = r.split == dir_left || r.split == dir_right ? axis_x : axis_y;
      const int old = r.split == dir_left || r.split == dir_up ? 1 : 0;
      split(node, axis, old, r.ratio, from);
      node_t* fresh = node->child(old ^ 1);
      fresh->host_window = node->host_window;
      node = fresh;
    }
    node->set_local(node->local_flags & ~dock_hidden_tab_bar);

    if (node == from) { node->check_hidden_bar = true; }
    else {
      if (node->windows.size > 0 && node->tab_bar == NULL) {
        node->tab_bar = tab_bar_create();
        for (window_t* window : node->windows) { tab_bar_add_tab(node->tab_bar, 0, window); }
      }
      if (from == NULL) {
        const id_t old_id = payload->dock_id;
        node->visible_window = payload;
        add_window(node, payload, true);
        if (old_id != 0) { rename_node(old_id, node->id); }
      }
      else {
        if (from->is_split_node()) {
          // the whole tree moves in. Windows here join its only node that has some
          if (node->windows.size > 0 && from->only_with_windows) {
            node_t* visible = from->only_with_windows;
            move_windows(visible, node);
            rename_node(node->id, visible->id);
          }
          if (node->is_central_node()) {
            node_t* central = find(from->last_focused_id);
            if (central == NULL || !is_below(central, from)) { central = first_leaf(from); }
            central->set_local(central->local_flags | dock_central_node);
            node->set_local(node->local_flags & ~dock_central_node);
            node->top()->central_node = central;
          }
          move_children(node, from);
        }
        else {
          const id_t old_id = from->id;
          move_windows(node, from);
          rename_node(old_id, node->id);
        }
        remove_node(from);
      }
    }
    if (node->tab_bar) { node->tab_bar->next_selected_tab_id = select; }
    mark_ini_settings_dirty();
  }

  // from gui_tabs.cpp: the tab was pulled away from its bar
  void dock_queue_undock_window(window_t* window) { requests.push_back({.payload = window}); }

  void dock_undock_requested() {
    if (!docking_on()) { return; }
    // by index: one can take away nodes the later ones name
    for (int i = 0; i < requests.size; i++) {
      if (requests[i].dock) { continue; }
      const request_t r = std::exchange(requests[i], request_t());
      if (r.payload) { undock_window(r.payload); }
      else if (r.target_node) { undock_node(r.target_node); }
    }
  }

  void start_mouse_moving_window_or_node(window_t* window, dock_node_t* base, bool undock) {
    context_t& g = *gui_context;
    node_t* node = (node_t*)base;
    // not the only one of its host, that one moves as a whole
    bool take_out = false;
    if (undock && node && node->visible_window && !(node->visible_window->flags & window_flags_no_move) &&
        !(node->merged_flags & dock_node_flags_no_undocking)) {
      take_out = node->top()->only_with_windows != node || node->top()->central_node != NULL;
    }
    const bool dragging = is_mouse_dragging(0);
    if (take_out) {
      if (dragging) { requests.push_back({.target_node = node}); }
    }
    else if ((is_mouse_clicked(0) || dragging) && g.moving_window != window) { start_mouse_moving_window(window); }
  }

  static void move_with_mouse(node_t* node, window_t* window) {
    context_t& g = *gui_context;
    start_mouse_moving_window(window);
    g.active_id_click_offset = g.io.MouseClickedPos[0] - node->pos;
    g.moving_window = window;
    node->want_mouse_move = false;
  }

  //------------------------------------------------------- the bar of a node

  struct bar_places_t {
    fan::rect_t title, tabs;
    fan::vec2 menu{}, close{};
  };
  static bar_places_t bar_places(const fan::vec2& pos, float width, bool close, bool menu) {
    context_t& g = *gui_context;
    const style_t& style = g.style;
    const float size = g.font_size, gap = style.ItemInnerSpacing.x, in = style.WindowBorderSize + style.FramePadding.x;
    bar_places_t p;
    fan::rect_t& r = p.tabs;
    p.title = r = fan::rect_t(pos.x, pos.y, pos.x + width, pos.y + size + style.FramePadding.y * 2.0f);
    r.min.x += in;
    r.max.x -= in;
    const float y = r.min.y + style.FramePadding.y;
    p.menu = fan::vec2(r.min.x, y);
    if (close) {
      p.close = fan::vec2(r.max.x - size, y);
      r.max.x -= size + gap;
    }
    if (menu && style.WindowMenuButtonPosition == dir_left) { r.min.x += size + gap; }
    else if (menu && style.WindowMenuButtonPosition == dir_right) {
      p.menu = fan::vec2(r.max.x - size, y);
      r.max.x -= size + gap;
    }
    return p;
  }

  static draw_flags_t round_as_in(const fan::rect_t& r, const fan::rect_t& outer) {
    const float near_ = gui_context->style.DockingSeparatorSize;
    const bool l = r.min.x <= outer.min.x + near_, rt = r.max.x >= outer.max.x - near_, t = r.min.y <= outer.min.y + near_,
               b = r.max.y >= outer.max.y - near_;
    return draw_flags_round_corners_none | (t && l ? draw_flags_round_corners_top_left : 0) |
           (t && rt ? draw_flags_round_corners_top_right : 0) | (b && l ? draw_flags_round_corners_bottom_left : 0) |
           (b && rt ? draw_flags_round_corners_bottom_right : 0);
  }

  static bool is_highlighted(node_t* node, node_t* root) {
    context_t& g = *gui_context;
    if (g.nav_window == NULL || root->last_focused_id != node->id) { return false; }
    window_t* window = g.nav_window->root_window;
    while (window->flags & window_flags_child_menu) { window = window->parent_window->root_window; }
    // through docks inside docked windows
    for (dock_node_t* n = window->dock_node_as_host ? window->dock_node_as_host : window->dock_node; n;
      n = n->host_window ? n->host_window->root_window->dock_node : NULL) {
      if ((n = n->root()) == root) { return true; }
    }
    return false;
  }

  static void window_menu(node_t* node) {
    tab_bar_t* bar = node->tab_bar;
    const bool left = gui_context->style.WindowMenuButtonPosition == dir_left;
    set_next_window_pos(
      node->pos + fan::vec2(left ? 0.0f : node->size.x, get_frame_height()), cond_always, fan::vec2(left ? 0.0f : 1.0f, 0.0f));
    if (!begin_popup("#WindowMenu")) { return; }
    node->is_focused = true;
    if (bar->tabs.size == 1) {
      if (menu_item("Hide tab bar###HideTabBar", NULL, node->is_hidden_tab_bar())) { node->want_hidden_tab_bar_toggle = true; }
    }
    else {
      for (tab_item_t& tab : bar->tabs) {
        if (tab.flags & tab_item_flags_button) { continue; }
        if (selectable(tab_bar_get_tab_name(bar, &tab), tab.id == bar->selected_tab_id)) { bar->next_selected_tab_id = tab.id; }
        same_line();
        text("   ");
      }
    }
    end_popup();
  }

  static void update_tab_bar(node_t* node, window_t* host) {
    context_t& g = *gui_context;
    style_t& style = g.style;
    const bool was_active = node->last_frame_active + 1 == g.frame_count;
    const bool closed_all = node->want_close_all && was_active;
    const id_t closed_one = was_active ? node->want_close_tab_id : 0;
    node->want_close_all = false;
    node->want_close_tab_id = 0;
    node_t* root = node->top();
    bool focused = is_highlighted(node, root);
    node->is_focused = focused;

    if (node->is_hidden_tab_bar() || node->is_no_tab_bar()) {
      node->visible_window = node->windows[0];
      if (focused || root->visible_window == NULL) { root->visible_window = node->visible_window; }
      if (node->tab_bar) { node->tab_bar->visible_tab_id = node->visible_window->tab_id; }
      return;
    }

    // a collapsed host still draws its bar
    const bool old_skip = host->skip_items, dock_space = node->is_dock_space();
    if (!dock_space) {
      host->skip_items = false;
      host->dc.menu_layer = true;
    }
    push_override_id(node->id);
    const bool fresh = node->tab_bar == NULL;
    if (fresh) { node->tab_bar = tab_bar_create(); }
    tab_bar_t* bar = node->tab_bar;
    id_t focus_tab = 0;

    const bool menu = !(node->merged_flags & dock_no_window_menu_button) && style.WindowMenuButtonPosition != dir_none;
    if (menu && is_popup_open("#WindowMenu")) {
      const id_t before = bar->next_selected_tab_id;
      window_menu(node);
      if (bar->next_selected_tab_id != 0 && bar->next_selected_tab_id != before) { focus_tab = bar->next_selected_tab_id; }
      focused |= node->is_focused;
    }

    const bar_places_t at = bar_places(node->pos, node->size.x, node->has_close_button, node->has_menu_button);
    const int old_count = bar->tabs.size;
    for (window_t* window : node->windows) {
      if (tab_bar_find_tab_by_id(bar, window->tab_id) == NULL) { tab_bar_add_tab(bar, tab_item_flags_unsorted, window); }
    }

    host->draw_list->add_rect_filled(at.title.min, at.title.max,
      get_color_u32(host->collapsed ? col_title_bg_collapsed
                    : focused       ? col_title_bg_active
                                    : col_title_bg),
      host->WindowRounding, round_as_in(at.title, host->rect()));
    if (menu) {
      if (collapse_button(host->get_id("#COLLAPSE"), at.menu, node)) { open_popup("#WindowMenu"); }
      if (is_item_active()) { focus_tab = bar->selected_tab_id; }
      if (is_item_hovered(hovered_flags_for_tooltip | hovered_flags_delay_normal) && g.hovered_id_timer > 0.5f) {
        set_tooltip("%s", "Click and drag to move or undock whole node.");
      }
    }

    // new ones go to the place they had last time
    int first_new = bar->tabs.size;
    while (first_new > 0 && (bar->tabs[first_new - 1].flags & tab_item_flags_unsorted)) {
      bar->tabs[--first_new].flags &= ~tab_item_flags_unsorted;
    }
    std::stable_sort(bar->tabs.begin() + first_new, bar->tabs.end(), [](const tab_item_t& a, const tab_item_t& b) {
      return (a.window->dock_order == -1 ? INT_MAX : a.window->dock_order) <
             (b.window->dock_order == -1 ? INT_MAX : b.window->dock_order);
    });
    if (g.nav_window && g.nav_window->root_window->dock_node == node) {
      bar->selected_tab_id = g.nav_window->root_window->tab_id;
    }
    if (fresh && tab_bar_find_tab_by_id(bar, node->selected_tab_id)) {
      bar->selected_tab_id = bar->next_selected_tab_id = node->selected_tab_id;
    }
    else if (bar->tabs.size > old_count) { bar->selected_tab_id = bar->next_selected_tab_id = bar->tabs.back().window->tab_id; }

    tab_bar_flags_t flags = tab_bar_flags_reorderable | tab_bar_flags_auto_select_new_tabs | tab_bar_flags_save_settings |
                            tab_bar_flags_dock_node | tab_bar_flags_draw_selected_overline;
    if (!host->collapsed && focused) { flags |= tab_bar_flags_is_focused; }
    bar->id = get_id("#TabBar");
    bar->separator_min_x = node->pos.x + host->WindowBorderSize;
    bar->separator_max_x = node->pos.x + node->size.x - host->WindowBorderSize;
    begin_tab_bar_ex(bar, at.tabs, flags);

    // each tab in its window's own colours
    fan::color old_colors[8]{};
    for (int i = 0; i < 8; i++) { old_colors[i] = style.Colors[tab_colors[i]]; }
    node->visible_window = NULL;
    for (window_t* window : node->windows) {
      const bool unsaved = (window->flags & window_flags_unsaved_document) != 0;
      if ((closed_all || closed_one == window->tab_id) && window->has_close_button && !unsaved) { continue; }
      if (window->last_frame_active + 1 < g.frame_count && was_active) { continue; }
      for (int i = 0; i < 8; i++) { style.Colors[tab_colors[i]] = fan::color::from_abgr(window->dock_tab_colors[i]); }
      bool open = true;
      tab_item_ex(bar, window->name, window->has_close_button ? &open : NULL,
        window->window_class.tab_item_flags_override_set | (unsaved ? tab_item_flags_unsaved_document : 0), window);
      if (!open) { node->want_close_tab_id = window->tab_id; }
      if (bar->visible_tab_id == window->tab_id) { node->visible_window = window; }
      window->dock_tab_item_rect = g.last_item_data.rect;
    }
    for (int i = 0; i < 8; i++) { style.Colors[tab_colors[i]] = old_colors[i]; }
    if (node->visible_window && (focused || root->visible_window == NULL)) { root->visible_window = node->visible_window; }

    // closes all. Dim while the shown one can not be closed
    if (node->has_close_button) {
      const bool enabled = node->visible_window && node->visible_window->has_close_button;
      if (!enabled) {
        push_item_flag(item_flags_disabled, true);
        fan::color quiet = style.Colors[col_text];
        quiet.a *= 0.4f;
        push_style_color(col_text, quiet);
      }
      if (close_button(host->get_id("#CLOSE"), at.close)) {
        node->want_close_all = true;
        for (tab_item_t& tab : bar->tabs) { tab_bar_close_tab(bar, &tab); }
      }
      if (!enabled) {
        pop_style_color();
        pop_item_flag();
      }
    }

    // the empty part of the bar moves all of it
    const id_t title_id = host->get_id("#TITLEBAR");
    if (g.hovered_id == 0 || g.hovered_id == title_id || g.active_id == title_id) {
      bool held;
      keep_alive_id(title_id);
      button_behavior(at.title, title_id, NULL, &held, button_flags_allow_overlap);
      if (g.hovered_id == title_id) { g.last_item_data.id = title_id; }
      if (held) {
        if (is_mouse_clicked(0)) { focus_tab = bar->selected_tab_id; }
        if (tab_item_t* tab = tab_bar_find_tab_by_id(bar, bar->selected_tab_id)) {
          start_mouse_moving_window_or_node(tab->window ? tab->window : node->host_window, node, false);
        }
      }
    }
    if (bar->next_selected_tab_id) { focus_tab = bar->next_selected_tab_id; }
    if (tab_item_t* tab = tab_bar_find_tab_by_id(bar, focus_tab)) {
      if (tab->window) { focus_window(tab->window); }
    }
    end_tab_bar();
    pop_id();
    if (!dock_space) {
      host->dc.menu_layer = false;
      host->skip_items = old_skip;
    }
  }

  //------------------------------------------------------- a node each frame

  // flags from above, and windows that closed or stopped being drawn leave
  static void update_flags(node_t* node) {
    context_t& g = *gui_context;
    if (node->parent_node) { node->shared_flags = node->parent_node->shared_flags & dock_inherit_mask; }
    node->has_central_below = false;
    for (int i = 0; i < 2; i++) {
      if (node->child(i)) { update_flags(node->child(i)); }
    }

    node->flags_of_windows = 0;
    const bool was_active = node->last_frame_active + 1 == g.frame_count;
    for (int i = 0; i < node->windows.size; i++) {
      window_t* window = node->windows[i];
      const bool closed = (node->want_close_all || node->want_close_tab_id == window->tab_id) && window->has_close_button &&
                          !(window->flags & window_flags_unsaved_document);
      if (window->dock_tab_want_close || (was_active && (closed || window->last_frame_active + 1 < g.frame_count))) {
        // it keeps the id and comes back to the same place
        const bool last = node->windows.size == 1 && !node->is_central_node();
        if (last) { hide_host(node); }
        remove_window(node, window, node->id);
        if (last) { return; }
        i--;
        continue;
      }
      node->flags_of_windows |= window->window_class.dock_node_flags_override_set;
    }
    node->merge();

    if (node->check_hidden_bar && node->windows.size == 1 && (node->merged_flags & dock_node_flags_auto_hide_tab_bar) &&
        !node->is_hidden_tab_bar()) {
      node->want_hidden_tab_bar_toggle = true;
    }
    node->check_hidden_bar = false;
    if (node->want_hidden_tab_bar_toggle && node->visible_window &&
        (node->visible_window->window_class.dock_node_flags_override_set & dock_hidden_tab_bar)) {
      node->want_hidden_tab_bar_toggle = false;
    }
    if (node->windows.size > 1) { node->set_local(node->local_flags & ~dock_hidden_tab_bar); }
    else if (node->want_hidden_tab_bar_toggle) { node->set_local(node->local_flags ^ dock_hidden_tab_bar); }
    node->want_hidden_tab_bar_toggle = false;
    update_visible(node);
  }

  static void find_info(node_t* node, node_t* root, node_t** first) {
    if (node->windows.size > 0) {
      if (*first == NULL) { *first = node; }
      root->with_windows++;
    }
    if (node->is_central_node()) { root->central_node = node; }
    for (int i = 0; i < 2; i++) {
      if (node->child(i)) { find_info(node->child(i), root, first); }
    }
  }

  static void update_root(node_t* root) {
    update_flags(root);
    node_t* first = NULL;
    root->with_windows = 0;
    find_info(root, root, &first);
    root->only_with_windows = root->with_windows == 1 ? first : NULL;
    if (first) {
      if (root->last_focused_id == 0) { root->last_focused_id = first->id; }
      root->window_class = first->windows[0]->window_class;
      for (int i = 1; i < first->windows.size; i++) {
        if (!first->windows[i]->window_class.docking_allow_unclassed) {
          root->window_class = first->windows[i]->window_class;
          break;
        }
      }
    }
    mark_central(root);
  }

  static bool drop_allowed(window_t* host, window_t* payload);

  // all of it but the central part
  static void fill_around(draw_list_t* list, const fan::rect_t& o, const fan::rect_t& in, std::uint32_t col) {
    const float x[4] = {o.min.x, in.min.x, in.max.x, o.max.x}, y[4] = {o.min.y, in.min.y, in.max.y, o.max.y};
    for (int row = 0; row < 3; row++) {
      for (int column = 0; column < 3; column++) {
        if ((row != 1 || column != 1) && x[column] < x[column + 1] && y[row] < y[row + 1]) {
          list->add_rect_filled(fan::vec2(x[column], y[row]), fan::vec2(x[column + 1], y[row + 1]), col);
        }
      }
    }
  }

  // nothing is docked in the middle: the mouse goes through to what is behind
  static void make_hole(node_t* root, window_t* host) {
    const fan::rect_t all = root->rect();
    fan::rect_t hole = root->central_node->rect();
    for (int a = 0; a < 2; a++) {
      // the splitters around it can still be caught
      if (hole.min[a] > all.min[a]) { hole.min[a] += windows_hover_padding; }
      if (hole.max[a] < all.max[a]) { hole.max[a] -= windows_hover_padding; }
    }
    if (hole.is_inverted()) { return; }
    const int frame = gui_context->frame_count;
    for (int i = holes.size - 1; i >= 0; i--) {
      if (holes[i].window == host || holes[i].window == host->parent_window || holes[i].frame < frame - 1) {
        holes.erase(holes.data + i);
      }
    }
    holes.push_back({host, hole, frame});
    if (host->parent_window) { holes.push_back({host->parent_window, hole, frame}); }
  }

  bool dock_window_hole(window_t* window, const fan::vec2& pos) {
    for (const hole_t& hole : holes) {
      if (hole.window == window && hole.frame >= gui_context->frame_count - 1 && hole.rect.contains(pos)) { return true; }
    }
    return false;
  }

  // a window of its own for a floating node, with no look of its own. begin without end
  static window_t* begin_host(node_t* node) {
    window_t* ref = node->windows.size > 0 ? node->windows[0] : NULL;
    if (node->place_by == place_t::window && ref) {
      set_next_window_pos(ref->pos);
      set_next_window_size(ref->size_full);
      set_next_window_collapsed(ref->collapsed);
    }
    else if (node->place_by == place_t::node_t) {
      set_next_window_pos(node->pos);
      set_next_window_size(node->size);
    }
    set_next_window_class(&node->window_class);
    set_next_window_bg_alpha(0.0f);

    char name[20];
    format_string(name, sizeof(name), "##DockNode_%02X", node->id);
    push_style_var(style_var_window_padding, fan::vec2(0, 0));
    begin(name, NULL,
      window_flags_no_scrollbar | window_flags_no_scroll_with_mouse | window_flags_dock_node_host |
        window_flags_no_focus_on_appearing | window_flags_no_saved_settings | window_flags_no_nav_focus |
        window_flags_no_collapse | window_flags_no_title_bar);
    pop_style_var();
    window_t* host = gui_context->current_window;
    drawn_by(node, host);
    host->dc.cursor_pos = host->pos;
    node->pos = host->pos;
    node->size = host->size;
    if (host->appearing) { bring_window_to_display_front(host); }
    return host;
  }

  static void update_node(node_t* node) {
    context_t& g = *gui_context;
    const bool root = node->is_root_node();
    node->last_frame_alive = g.frame_count;
    node->central_node = NULL;
    node->only_with_windows = NULL;
    if (root) { update_root(node); }
    if (node->tab_bar && node->is_no_tab_bar()) { remove_tab_bar(node); }

    // floating with one window or none: that window is as if not docked
    if (node->is_floating_node() && ((node->windows.size <= 1 && node->is_leaf_node() &&
                                       (node->windows.size == 0 || !node->windows[0]->window_class.docking_always_tab_bar)) ||
                                      node->with_windows == 0)) {
      if (node->windows.size == 1) {
        window_t* single = node->windows[0];
        node->pos = single->pos;
        node->size = single->size_full;
        node->place_by = place_t::window;
        if (node->host_window && g.nav_window == node->host_window) { focus_window(single); }
      }
      hide_host(node);
      node->waits_for_size = false;
      node->want_close_all = false;
      node->want_close_tab_id = 0;
      node->has_close_button = node->has_menu_button = false;
      node->last_frame_active = g.frame_count;
      if (node->want_mouse_move && node->windows.size == 1) { move_with_mouse(node, node->windows[0]); }
      return;
    }

    // the window still finds its size, the host waits for it
    if (node->is_visible && node->host_window == NULL && node->is_floating_node() && node->is_leaf_node()) {
      window_t* ref = node->windows[0];
      for (window_t* window : node->windows) {
        if (node->selected_tab_id != 0 && window->tab_id == node->selected_tab_id) { ref = window; }
      }
      if (ref->auto_fit_frames_x > 0 || ref->auto_fit_frames_y > 0) {
        node->waits_for_size = true;
        return;
      }
    }

    node->has_menu_button = node->windows.size > 0 && !(node->merged_flags & dock_no_window_menu_button);
    node->has_close_button = false;
    for (window_t* window : node->windows) {
      node->has_close_button |= window->has_close_button;
      // one tab in a dock space is docked too, its begin says so
      window->dock_is_active = node->windows.size > 1;
    }
    if (node->merged_flags & dock_no_close_button) { node->has_close_button = false; }

    window_t* host = NULL;
    bool begun = false;
    if (node->is_dock_space()) { host = node->host_window; }
    else {
      if (root && node->is_visible) {
        host = begin_host(node);
        begun = true;
        node->place_by = place_t::auto_;
      }
      else if (node->parent_node) {
        node->host_window = host = node->parent_node->host_window;
        node->place_by = place_t::auto_;
      }
      if (node->want_mouse_move && node->host_window) { move_with_mouse(node, node->host_window); }
    }

    // which node had the keyboard last, also when a dock inside it has it now
    if (root) {
      for (window_t* window = g.nav_window ? g.nav_window->root_window : NULL; window && window->dock_node;) {
        dock_node_t* top = window->dock_node->root();
        if (top == node) {
          node->last_focused_id = window->dock_node->id;
          break;
        }
        window = top->host_window ? top->host_window->root_window : NULL;
      }
    }

    const bool see_through = root && host && (node->merged_flags & dock_node_flags_passthru_central_node);
    const bool hole = see_through && node->central_node && node->central_node->is_empty();
    if (hole) {
      const payload_t* drag = get_drag_drop_payload();
      if (!(drag && drag->is_data_type(payload_window) && drop_allowed(host, *(window_t**)drag->data))) { make_hole(node, host); }
    }

    if (root && host) {
      set_pos_size(node, host->pos, host->size);
      push_style_color(col_separator, g.style.Colors[col_border]);
      push_style_color(col_separator_active, g.style.Colors[col_resize_grip_active]);
      push_style_color(col_separator_hovered, g.style.Colors[col_resize_grip_hovered]);
      update_splitters(node);
      pop_style_color(3);
    }

    // what is behind
    if (host) {
      host->draw_list->channels_set_current(channel_back);
      if (node->is_empty() && node->is_visible) {
        node->back_color = (node->merged_flags & dock_node_flags_passthru_central_node) ? 0 : get_color_u32(col_docking_empty_bg);
        node->back_frame = g.frame_count;
        if (node->back_color != 0) { host->draw_list->add_rect_filled(node->pos, node->pos + node->size, node->back_color); }
      }
      if (see_through && node->is_visible) {
        const std::uint32_t col = get_color_u32(col_window_bg);
        if (hole) { fill_around(host->draw_list, node->rect(), node->central_node->rect(), col); }
        else { host->draw_list->add_rect_filled(node->pos, node->pos + node->size, col); }
      }
      host->draw_list->channels_set_current(channel_front);
    }

    if (host && node->windows.size > 0) { update_tab_bar(node, host); }
    else {
      node->want_close_all = node->is_focused = false;
      node->want_close_tab_id = 0;
    }
    if (node->tab_bar && node->tab_bar->selected_tab_id) { node->selected_tab_id = node->tab_bar->selected_tab_id; }
    else if (node->windows.size > 0) { node->selected_tab_id = node->windows[0]->tab_id; }

    if (host && node->is_visible && root && (g.moving_window == NULL || g.moving_window->root_window_dock_tree != host)) {
      dock_drop_target(host);
    }
    node->last_frame_active = g.frame_count;
    if (host) {
      for (int i = 0; i < 2; i++) {
        if (node->child(i)) { update_node(node->child(i)); }
      }
      if (root) { render_window_outer_borders(host); }
    }
    if (begun) { end(); }
  }

  void dock_new_frame() {
    context_t& g = *gui_context;
    if (!docking_on()) {
      if (g.dock_nodes.size > 0) { clear_nodes(true); }
      requests.resize(0);
      return;
    }
    dock_undock_requested();
    for (int i = 0; i < requests.size; i++) {
      if (requests[i].dock) { dock_now(std::exchange(requests[i], request_t())); }
    }
    requests.resize(0);

    // by id: a node can go while another is updated
    static vector_t<id_t> floating;
    floating.resize(0);
    for (dock_node_t* node : g.dock_nodes) {
      if (node->is_floating_node()) { floating.push_back(node->id); }
    }
    for (id_t id : floating) {
      if (node_t* node = find(id)) {
        if (node->is_floating_node()) { update_node(node); }
      }
    }
  }

  // a node whose window drew nothing this frame keeps the last colour, no blink
  void dock_end_frame() {
    context_t& g = *gui_context;
    for (dock_node_t* base : g.dock_nodes) {
      node_t* node = (node_t*)base;
      window_t* host = node->host_window;
      if (node->last_frame_active != g.frame_count || !node->is_visible || host == NULL || !node->is_leaf_node() ||
          node->back_frame == g.frame_count) {
        continue;
      }
      const fan::rect_t rect(node->pos + fan::vec2(0.0f, get_frame_height()), node->pos + node->size);
      host->draw_list->channels_set_current(channel_back);
      host->draw_list->add_rect_filled(rect.min, rect.max, node->back_color ? node->back_color : get_color_u32(col_window_bg),
        host->WindowRounding, round_as_in(rect, host->rect()));
    }
  }

  //------------------------------------------------------- windows

  static void store_tab_colors(window_t* window) {
    for (int i = 0; i < 8; i++) { window->dock_tab_colors[i] = gui_context->style.Colors[tab_colors[i]].get_gui_color(); }
  }

  bool dock_wants_own_tab_bar(window_t* window) {
    return window->window_class.docking_always_tab_bar &&
           !(window->flags & (window_flags_child_window | window_flags_no_title_bar | window_flags_no_docking));
  }

  void dock_set_window(window_t* window, id_t id, cond_t cond) {
    // once, unless the settings file knows the window. pos_conds says so at its first begin
    int* left = first_conds.get_int_ref(window->id, window->pos_conds);
    if (cond == cond_appearing ? !window->appearing : cond != 0 && cond != cond_always && !(*left & cond)) { return; }
    *left &= ~(cond_once | cond_first_use_ever);
    if (window->dock_id == id) { return; }
    if (node_t* node = find(id)) {
      if (node->is_split_node()) {
        node_t* root = node->top();
        id = root->central_node ? root->central_node->id : root->last_focused_id;
        if (window->dock_id == id) { return; }
      }
    }
    if (window->dock_node) { remove_window((node_t*)window->dock_node, window, 0); }
    window->dock_id = id;
  }

  static node_t* bind_window(window_t* window) {
    node_t* node = find(window->dock_id);
    if (node && node->is_split_node()) {
      undock_window(window);
      return NULL;
    }
    if (node == NULL) {
      node = add_node(window->dock_id);
      node->place_by = place_t::window;
      node->last_frame_alive = gui_context->frame_count;
    }
    // hidden until now: find the place it is going to have
    if (!node->is_visible) {
      node_t* top = node;
      while (!top->is_visible && top->parent_node) { top = top->parent(); }
      clear_central(top->top());
      mark_central(top->top());
      set_pos_size(top, top->pos, top->size, node);
    }
    // the others move aside in the next frame
    const bool was_visible = node->is_visible;
    add_window(node, window, true);
    node->is_visible = was_visible;
    return node;
  }

  void dock_begin_window(window_t* window, bool* p_open) {
    context_t& g = *gui_context;
    window->dock_is_active = window->dock_node_is_visible = window->dock_tab_is_visible = false;
    if (dock_wants_own_tab_bar(window)) {
      if (window->dock_id == 0) { window->dock_id = free_node_id(); }
    }
    else {
      if (window->dock_id == 0 && window->dock_node == NULL) { return; }
      // the program puts it somewhere itself
      const cond_t cond = g.next_window_data.pos_cond ? g.next_window_data.pos_cond : cond_always;
      if ((window->flags & window_flags_no_docking) || (g.next_window_data.has_pos && (window->pos_conds & cond))) {
        undock_window(window);
        return;
      }
    }
    node_t* node = (node_t*)window->dock_node;
    if (node == NULL) { node = bind_window(window); }
    if (node == NULL) { return; }

    // its dock space is not drawn any more. Only later in this frame: wait
    if (node->last_frame_alive < g.frame_count) {
      if (node->top()->last_frame_alive < g.frame_count) { undock_window(window); }
      else { window->dock_is_active = true; }
      return;
    }
    store_tab_colors(window);
    if (node->host_window == NULL) {
      if (node->waits_for_size) { window->dock_is_active = true; }
      if (node->windows.size > 1 && window->appearing) { hide_for_host(window); }
      return;
    }
    node->waits_for_size = false;
    const bool keep_only = (node->merged_flags & dock_node_flags_keep_alive_only) != 0;
    // the window comes before its dock space
    if (!keep_only && node->host_window->last_frame_active != g.frame_count) {
      undock_window(window);
      return;
    }

    set_next_window_pos(node->pos);
    set_next_window_size(node->size);
    window->dock_is_active = window->dock_node_is_visible = true;
    if (keep_only) { return; }
    window->dock_tab_is_visible = node->visible_window == window;
    window->flags |= window_flags_child_window | window_flags_no_resize;
    window->child_flags |= child_flags_always_use_window_padding;
    if (node->is_hidden_tab_bar() || node->is_no_tab_bar()) { window->flags |= window_flags_no_title_bar; }
    else { window->flags &= ~window_flags_no_title_bar; }
    if (node->tab_bar && window->was_active) {
      tab_item_t* tab = tab_bar_find_tab_by_id(node->tab_bar, window->tab_id);
      window->dock_order = tab ? (short)node->tab_bar->tabs.index_from_ptr(tab) : (short)-1;
    }
    if (p_open && (node->want_close_all || node->want_close_tab_id == window->tab_id)) { *p_open = false; }
    window->child_id = node->host_window->get_id(window->name);
    if (window->dock_tab_is_visible) {
      // begin draws it now
      node->back_frame = g.frame_count;
      if (!(window->flags & window_flags_no_background)) { node->back_color = get_window_bg_color(window); }
    }
  }

  //------------------------------------------------------- dragging one onto another

  struct preview_t {
    node_t* target = NULL;
    fan::vec2 pos{}, size{}; // where it would be
    bool close = false, menu = false, allowed = false, center = false, sides = false, exact = false;
    dir_t dir = dir_none; // exact: the mouse is on a box
    float ratio = 0.0f;
    fan::rect_t boxes[5] = {inside_out(), inside_out(), inside_out(), inside_out(), inside_out()}; // by direction + 1
    static fan::rect_t inside_out() { return fan::rect_t(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX); }
  };

  void dock_drag_window(window_t* window) {
    context_t& g = *gui_context;
    if (g.io.ConfigDockingWithShift != g.io.KeyShift) {
      if (g.io.ConfigDockingWithShift && g.mouse_stationary_timer >= 1.0f && g.active_id != 0) {
        set_tooltip("%s", "Hold SHIFT to enable Docking window.");
      }
      return;
    }
    g.last_item_data.id = window->move_id;
    window = window->root_window_dock_tree;
    // by its title. Moved by its middle it does not dock
    const bool by_title = g.io.ConfigDockingWithShift ||
                          fan::rect_t(0, 0, window->size_full.x, get_frame_height()).contains(g.active_id_click_offset);
    if (by_title && begin_drag_drop_source(drag_drop_flags_source_no_preview_tooltip |
                                           drag_drop_flags_source_no_hold_to_open_others | drag_drop_flags_payload_auto_expire)) {
      set_drag_drop_payload(payload_window, &window, sizeof(window));
      end_drag_drop_source();
      store_tab_colors(window);
    }
  }

  static bool drop_allowed_one(window_t* payload, window_t* host) {
    context_t& g = *gui_context;
    dock_node_t* node = host->dock_node_as_host;
    // it was drawn before the dock space, it could not stay in it
    if (node && node->is_dock_space() && payload->last_frame_active == g.frame_count) { return false; }
    const window_class_t& a = node ? node->window_class : host->window_class;
    const window_class_t& b = payload->window_class;
    if (a.class_id != b.class_id && !(a.class_id != 0 && a.docking_allow_unclassed && b.class_id == 0) &&
        !(b.class_id != 0 && b.docking_allow_unclassed && a.class_id == 0)) {
      return false;
    }
    // not out of an open popup
    for (const popup_data_t& popup : g.open_popup_stack) {
      if (popup.window && is_window_within_begin_stack_of(payload, popup.window)) { return false; }
    }
    return true;
  }

  static bool drop_allowed(window_t* host, window_t* payload) {
    dock_node_t* node = payload->dock_node_as_host;
    if (node == NULL) { return drop_allowed_one(payload, host); }
    if (node->is_split_node()) { return true; }
    for (window_t* window : node->windows) {
      if (drop_allowed_one(window, host)) { return true; }
    }
    return false;
  }

  // a box to drop on, and whether the mouse is on it
  static bool drop_box(const fan::rect_t& parent, dir_t dir, bool outer, const fan::vec2& mouse, fan::rect_t* box) {
    context_t& g = *gui_context;
    const float base =
      min_of(g.font_size * 1.5f, max_of(g.font_size * 0.5f, min_of(parent.get_width(), parent.get_height()) / 8.0f));
    const float w = trunc(outer ? base * 1.50f : base), h = trunc(outer ? base * 0.80f : base * 0.90f);
    const fan::vec2 off = outer ? trunc(parent.get_size() * 0.5f - fan::vec2(h, h)) : trunc(fan::vec2(w * 2.40f, w * 2.40f));
    const fan::vec2 c = trunc(parent.get_center());
    fan::vec2 at = c, half(w, w);
    if (dir == dir_up || dir == dir_down) { at.y += dir == dir_up ? -off.y : off.y, half = fan::vec2(w, h); }
    else if (dir == dir_left || dir == dir_right) { at.x += dir == dir_left ? -off.x : off.x, half = fan::vec2(h, w); }
    *box = fan::rect_t(at - half, at + half);
    if (outer) { return box->contains(mouse); }

    // around the centre the nearest one, there are no gaps between them
    const fan::vec2 d = mouse - c;
    const float far2 = d.length_squared(), near_ = w * 1.4f, wide = w * (1.4f + 1.2f);
    if (far2 < near_ * near_) { return dir == dir_none; }
    if (far2 < wide * wide) {
      return dir == (std::fabs(d.x) > std::fabs(d.y) ? (d.x > 0.0f ? dir_right : dir_left) : (d.y > 0.0f ? dir_down : dir_up));
    }
    fan::rect_t hit = *box;
    hit.expand(trunc(w * 0.30f));
    return hit.contains(mouse);
  }

  static preview_t setup_preview(window_t* host, node_t* node, window_t* payload, bool on_bar, bool outer) {
    context_t& g = *gui_context;
    preview_t p;
    node_t* from = (node_t*)payload->dock_node_as_host;
    node_t* rect_of = node && !node->is_visible ? node->top() : node;
    const dock_node_flags_t src = from ? from->merged_flags : payload->window_class.dock_node_flags_override_set;
    const dock_node_flags_t dst = node ? node->merged_flags : host->window_class.dock_node_flags_override_set;
    const bool empty = node && node->is_empty(), central = node && node->is_central_node();
    p.center = !outer && !(dst & dock_no_docking_over_me) && !((dst & dock_node_flags_no_docking_over_cenrtal_node) && central) &&
               !(!empty && from && from->is_split_node() && from->only_with_windows == NULL) &&
               !((src & dock_no_docking_over_other) && !empty) && !((src & dock_no_docking_over_empty) && empty);
    p.sides = !(dst & dock_node_flags_no_docking_split) && (outer || !(central && node->parent_node == NULL)) &&
              !(src & dock_no_docking_split_other);
    p.close = (node ? node->has_close_button : host->has_close_button) || payload->has_close_button;
    p.menu = node || !(host->flags & window_flags_no_collapse);
    p.pos = rect_of ? rect_of->pos : host->pos;
    p.size = rect_of ? rect_of->size : host->size;
    p.target = node;
    if (!host->collapsed) {
      for (int dir = dir_none; dir < dir_count; dir++) {
        if ((dir == dir_none ? p.center : p.sides) &&
            drop_box(fan::rect_t(p.pos, p.pos + p.size), (dir_t)dir, outer, g.io.MousePos, &p.boxes[dir + 1])) {
          p.dir = (dir_t)dir;
          p.exact = true;
        }
      }
    }
    p.allowed = (p.dir != dir_none || p.center) && (on_bar || p.exact || g.io.ConfigDockingWithShift);

    if (p.dir != dir_none) {
      // the size it has, or half
      const int a = p.dir == dir_left || p.dir == dir_right ? 0 : 1;
      const bool after = p.dir == dir_right || p.dir == dir_down;
      const float whole = p.size[a], gap = g.style.ItemInnerSpacing.x, room = whole - gap, want = payload->size[a];
      const float size = want > 0.0f && want <= room * 0.5f ? want : trunc_(room * 0.5f);
      const float ratio = saturate(size / whole);
      if (after) { p.pos[a] += trunc_(room - size) + gap; }
      p.size[a] = size;
      p.ratio = after ? 1.0f - ratio : ratio;
    }
    return p;
  }

  static fan::vec2 tab_size(window_t* window) {
    return tab_item_calc_size(window->name, window->has_close_button || (window->flags & window_flags_unsaved_document));
  }

  static void draw_preview(window_t* host, node_t* node, window_t* payload, const preview_t& p) {
    context_t& g = *gui_context;
    draw_list_t* list = get_foreground_draw_list();
    dock_node_t* from = payload->dock_node_as_host;
    const float gap = g.style.ItemInnerSpacing.x;
    const bool with_tabs = from == NULL || from->windows.size > 0;
    if (p.allowed) {
      fan::rect_t r(p.pos, p.pos + p.size);
      if (p.dir == dir_none && with_tabs) { r.min.y += get_frame_height(); }
      list->add_rect_filled(
        r.min, r.max, get_color_u32(col_docking_preview, 0.40f), host->WindowRounding, round_as_in(r, host->rect()));
    }

    // the tabs it would add
    if (p.allowed && with_tabs && p.dir == dir_none && p.center) {
      const fan::rect_t bar = bar_places(p.pos, p.size.x, p.close, p.menu).tabs;
      fan::vec2 pos = bar.min;
      if (node && node->tab_bar) {
        pos.x += gap + (node->has_bar() ? node->tab_bar->width_all_tabs : tab_size(node->windows[0]).x);
      }
      else if (!(host->flags & window_flags_dock_node_host)) { pos.x += gap + tab_size(host).x; }
      tab_bar_t* tabs = from ? from->tab_bar : NULL;
      for (int i = 0; i < (tabs ? tabs->tabs.size : 1); i++) {
        window_t* window = tabs ? tabs->tabs[i].window : payload;
        if (window == NULL || !drop_allowed_one(window, host)) { continue; }
        const fan::vec2 size = tab_size(window);
        const fan::rect_t bb(pos, pos + size);
        pos.x += size.x + gap;
        const tab_item_flags_t flags = (window->flags & window_flags_unsaved_document) ? tab_item_flags_unsaved_document : 0;
        const bool clip = !bar.contains(bb);
        push_style_color(col_text, get_color_u32(window->dock_tab_colors[0]));
        if (clip) { list->push_clip_rect(bar.min, bar.max); }
        tab_item_background(list, bb, flags, get_color_u32(window->dock_tab_colors[3]));
        tab_item_label(list, bb, flags, g.style.FramePadding, window->name, 0, 0, false, NULL, NULL);
        if (clip) { list->pop_clip_rect(); }
        pop_style_color();
      }
    }

    const float rounding = max_of(3.0f, g.style.FrameRounding);
    const std::uint32_t lines = get_color_u32(col_nav_windowing_highlight, 0.60f);
    for (int dir = dir_none; dir < dir_count; dir++) {
      const fan::rect_t& box = p.boxes[dir + 1];
      if (!box.is_inverted()) {
        fan::rect_t in = box;
        in.expand(-2.0f);
        const fan::vec2 c = floor(in.get_center());
        list->add_rect_filled(
          box.min, box.max, get_color_u32(col_docking_preview, p.exact && p.dir == dir ? 1.00f : 0.70f), rounding);
        list->add_rect(in.min, in.max, lines, rounding);
        if (dir == dir_left || dir == dir_right) { list->add_line(fan::vec2(c.x, in.min.y), fan::vec2(c.x, in.max.y), lines); }
        if (dir == dir_up || dir == dir_down) { list->add_line(fan::vec2(in.min.x, c.y), fan::vec2(in.max.x, c.y), lines); }
      }
      if (node && (node->merged_flags & dock_node_flags_no_docking_split)) { return; }
    }
  }

  void dock_drop_target(window_t* window) {
    context_t& g = *gui_context;
    if (!g.drag_drop_active || !begin_drag_drop_target_custom(window->rect(), window->id)) { return; }
    const payload_t& drag = g.drag_drop_payload;
    window_t* payload = drag.is_data_type(payload_window) ? *(window_t**)drag.data : NULL;
    if (payload && drop_allowed(window, payload) &&
        accept_drag_drop_payload(
          payload_window, drag_drop_flags_accept_before_delivery | drag_drop_flags_accept_no_draw_default_rect)) {
      node_t* node = (node_t*)window->dock_node;
      const bool host = window->dock_node_as_host != NULL;
      if (host) {
        // an empty dock space, or between its nodes
        node = visible_at((node_t*)window->dock_node_as_host, g.io.MousePos);
        if (node && node->is_dock_space() && node->is_root_node()) {
          node = node->central_node && node->is_leaf_node() ? (node_t*)node->central_node : first_leaf(node);
        }
      }
      const fan::rect_t bar = node && node->has_bar()
                                ? node->tab_bar->bar_rect
                                : fan::rect_t(window->pos, window->pos + fan::vec2(window->size.x, get_frame_height()));
      const bool on_bar = g.io.ConfigDockingWithShift || is_mouse_hovering_rect(bar.min, bar.max);
      if ((drag.is_preview() || drag.is_delivery()) && (node || !host)) {
        // beside this node, or beside all of them at the edges
        preview_t inner, outer;
        if (node && (node->parent_node || node->is_central_node() || !node->is_leaf_node())) {
          outer = setup_preview(window, node->top(), payload, on_bar, true);
        }
        if (node == NULL || node->is_leaf_node()) { inner = setup_preview(window, node, payload, on_bar, false); }
        if (outer.exact) { inner.allowed = false; }
        draw_preview(window, node, payload, inner);
        draw_preview(window, node, payload, outer);
        const preview_t& p = outer.exact ? outer : inner;
        if (p.allowed && drag.is_delivery()) {
          requests.push_back(
            {.dock = true, .target = window, .payload = payload, .target_node = p.target, .split = p.dir, .ratio = p.ratio});
        }
      }
    }
    end_drag_drop_target();
  }

  //------------------------------------------------------- dock space

  static void add_dock_space(id_t id, dock_node_flags_t flags, const window_class_t* window_class) {
    context_t& g = *gui_context;
    window_t* window = get_current_window();
    if (window->skip_items) { flags |= dock_node_flags_keep_alive_only; }
    const bool keep_only = (flags & dock_node_flags_keep_alive_only) != 0;
    node_t* node = find(id);
    if (node == NULL) {
      node = add_node(id);
      node->set_local(dock_central_node);
    }
    node->shared_flags = flags;
    node->window_class = window_class ? *window_class : window_class_t();
    const bool again = node->last_frame_active == g.frame_count;
    node->set_local(node->local_flags | dock_space);
    if (keep_only) { node->last_frame_alive = g.frame_count; }
    if (keep_only || again) { return; }

    const fan::vec2 room = get_content_region_avail(), size(max_of(room.x, 4.0f), max_of(room.y, 4.0f));
    node->pos = window->dc.cursor_pos;
    node->size = node->size_ref = size;
    set_next_window_pos(node->pos);
    set_next_window_size(node->size);
    char name[256];
    format_string(name, sizeof(name), "%s/DockSpace_%08X", window->name, id);
    push_style_var(style_var_child_border_size, 0.0f);
    begin(name, NULL,
      window_flags_child_window | window_flags_dock_node_host | window_flags_no_saved_settings | window_flags_no_resize |
        window_flags_no_collapse | window_flags_no_title_bar | window_flags_no_scrollbar | window_flags_no_scroll_with_mouse |
        window_flags_no_background);
    pop_style_var();
    window_t* host = g.current_window;
    drawn_by(node, host);
    host->child_id = window->get_id(name);
    if (node->is_leaf_node() && !node->is_central_node()) { node->set_local(node->local_flags | dock_central_node); }
    update_node(node);
    end();
    item_size(size);
    item_add(fan::rect_t(node->pos, node->pos + size), id, NULL, item_flags_no_nav);
    if ((g.last_item_data.status_flags & item_status_flags_hovered_rect) && g.hovered_window &&
        is_window_child_of(g.hovered_window, host, false, true)) {
      g.last_item_data.status_flags |= item_status_flags_hovered_window;
    }
  }

  id_t dock_space_over_viewport(
    id_t id, const viewport_t* viewport, dock_node_flags_t flags, const window_class_t* window_class) {
    if (viewport == NULL) { viewport = get_main_viewport(); }
    set_next_window_pos(viewport->work_pos);
    set_next_window_size(viewport->work_size);
    window_flags_t window_flags = window_flags_no_title_bar | window_flags_no_collapse | window_flags_no_resize |
                                  window_flags_no_move | window_flags_no_docking | window_flags_no_bring_to_front_on_focus |
                                  window_flags_no_nav_focus;
    if (flags & dock_node_flags_passthru_central_node) { window_flags |= window_flags_no_background; }
    if (flags & dock_node_flags_keep_alive_only) { window_flags |= window_flags_no_mouse_inputs; }
    char name[32];
    format_string(name, sizeof(name), "WindowOverViewport_%08X", viewport->id);
    push_style_var(style_var_window_rounding, 0.0f);
    push_style_var(style_var_window_border_size, 0.0f);
    push_style_var(style_var_window_padding, fan::vec2(0.0f, 0.0f));
    begin(name, NULL, window_flags);
    pop_style_var(3);
    if (id == 0) { id = get_id("DockSpace"); }
    if (docking_on()) { add_dock_space(id, flags, window_class); }
    end();
    return id;
  }

  //------------------------------------------------------- the settings file

  // all nodes go, windows with them
  static void clear_nodes(bool forget) {
    context_t& g = *gui_context;
    requests.resize(0);
    holes.resize(0);
    for (window_t* window : g.windows) {
      window->dock_node_as_host = NULL;
      if (window->dock_node) {
        window->dock_node = NULL;
        window->dock_is_active = window->dock_node_is_visible = window->dock_tab_is_visible = window->dock_tab_want_close = false;
        orphan(window);
      }
      if (forget) { window->dock_id = 0; }
    }
    while (g.dock_nodes.size > 0) { delete_node((node_t*)g.dock_nodes.back()); }
  }

  static void clear_saved() {
    saved.resize(0);
    clear_nodes(true);
  }

  static const struct {
    const char* name;
    dock_node_flags_t flag;
  } flag_names[] = {{"NoResize", dock_node_flags_no_resize}, {"CentralNode", dock_central_node}, {"NoTabBar", dock_no_tab_bar},
    {"HiddenTabBar", dock_hidden_tab_bar}, {"NoWindowMenuButton", dock_no_window_menu_button},
    {"NoCloseButton", dock_no_close_button}};

  static void* open_saved(const char* name) { return strcmp(name, "Data") == 0 ? (void*)1 : NULL; }

  static void read_line(void*, const char* line) {
    // all of the format or nothing, a space in it is any number of them
    const auto read = [&](const char* format, auto*... to) {
      int used = 0;
      if (sscanf(line, format, to..., &used) != (int)sizeof...(to)) { return false; }
      line += used;
      return true;
    };
    saved_node_t n;
    while (char_is_blank_a(*line)) { line++; }
    if (strncmp(line, "DockNode", 8) == 0) { line += 8; }
    else if (strncmp(line, "DockSpace", 9) == 0) { line += 9, n.flags |= dock_space; }
    else { return; }
    if (!read(" ID=0x%08X%n", &n.id)) { return; }
    read(" Parent=0x%08X%n", &n.parent);
    read(" Window=0x%08X%n", &n.window);
    if (n.parent != 0) { read(" SizeRef=%i,%i%n", &n.size_ref[0], &n.size_ref[1]); }
    else if (!read(" Pos=%i,%i%n", &n.pos[0], &n.pos[1]) || !read(" Size=%i,%i%n", &n.size[0], &n.size[1])) { return; }
    char c = 0;
    if (read(" Split=%c%n", &c)) { n.axis = c == 'X' ? axis_x : c == 'Y' ? axis_y : axis_none; }
    for (const auto& f : flag_names) {
      char format[40];
      int on = 0;
      format_string(format, sizeof(format), " %s=%%d%%n", f.name);
      if (read(format, &on) && on != 0) { n.flags |= f.flag; }
    }
    read(" Selected=0x%08X%n", &n.selected);
    saved.push_back(n);
  }

  static saved_node_t* find_saved(id_t id) {
    for (saved_node_t& n : saved) {
      if (n.id == id && id != 0) { return &n; }
    }
    return NULL;
  }

  // nodes nothing is in any more. Children come after their parents in the file
  static void drop_unused() {
    struct use_t {
      id_t root = 0;
      int children = 0, windows = 0, windows_below = 0;
    };
    vector_t<use_t> uses;
    uses.resize(saved.size, use_t());
    const auto use_of = [&](id_t id) -> use_t* {
      saved_node_t* n = find_saved(id);
      return n ? &uses[saved.index_from_ptr(n)] : NULL;
    };
    for (int i = 0; i < saved.size; i++) {
      use_t* parent = use_of(saved[i].parent);
      uses[i].root = parent ? parent->root : saved[i].id;
      if (parent) { parent->children++; }
      uses[i].windows = dock_count_saved(saved[i].id);
    }
    for (int i = 0; i < saved.size; i++) {
      if (use_t* root = use_of(uses[i].root)) { root->windows_below += uses[i].windows; }
    }
    vector_t<id_t> gone;
    for (int i = 0; i < saved.size; i++) {
      const use_t& u = uses[i];
      const use_t* root = use_of(u.root);
      if (u.windows > 1) { continue; }
      const bool alone = saved[i].parent == 0 && u.children == 0;
      if ((alone && (u.windows == 0 || !(saved[i].flags & dock_central_node))) || root == NULL || root->windows_below == 0) {
        gone.push_back(saved[i].id);
      }
    }
    for (id_t id : gone) {
      find_saved(id)->id = 0;
      dock_rename_saved(id, 0);
    }
  }

  static void apply_saved() {
    context_t& g = *gui_context;
    if (g.windows.size == 0) { drop_unused(); }
    for (const saved_node_t& n : saved) {
      node_t* parent = find(n.parent);
      if (n.id == 0 || find(n.id) || (n.parent != 0 && (parent == NULL || parent->child_nodes[1]))) { continue; }
      node_t* node = add_node(n.id);
      node->pos = fan::vec2((float)n.pos[0], (float)n.pos[1]);
      node->size = fan::vec2((float)n.size[0], (float)n.size[1]);
      node->size_ref = fan::vec2((float)n.size_ref[0], (float)n.size_ref[1]);
      node->selected_tab_id = n.selected;
      node->split_axis = (axis_t)n.axis;
      node->set_local(n.flags & dock_saved_mask);
      if (parent) {
        node->parent_node = parent;
        parent->child_nodes[parent->child_nodes[0] ? 1 : 0] = node;
      }
    }
    // a broken file: one child alone is no split
    for (int i = 0; i < g.dock_nodes.size; i++) {
      if (g.dock_nodes[i]->child_nodes[0] && g.dock_nodes[i]->child_nodes[1] == NULL) {
        merge_children((node_t*)g.dock_nodes[i], (node_t*)g.dock_nodes[i]->child_nodes[0]);
        i = -1;
      }
    }
    // windows already open go in at once, else they would blink
    for (window_t* window : g.windows) {
      if (window->dock_id != 0 && window->dock_node == NULL && window->last_frame_active >= g.frame_count - 1) {
        if (node_t* node = find(window->dock_id)) {
          if (node->is_leaf_node()) { add_window(node, window, true); }
        }
      }
    }
  }

  static void save_node(node_t* node, int depth) {
    saved_node_t n;
    n.id = node->id;
    n.parent = node->parent_node ? node->parent_node->id : 0;
    n.window =
      node->is_dock_space() && node->host_window && node->host_window->parent_window ? node->host_window->parent_window->id : 0;
    n.selected = node->selected_tab_id;
    n.axis = node->is_split_node() ? node->split_axis : axis_none;
    n.depth = depth;
    n.flags = node->local_flags & dock_saved_mask;
    for (int a = 0; a < 2; a++) {
      n.pos[a] = (int)node->pos[a];
      n.size[a] = (int)node->size[a];
      n.size_ref[a] = (int)node->size_ref[a];
    }
    saved.push_back(n);
    for (int i = 0; i < 2; i++) {
      if (node->child(i)) { save_node(node->child(i), depth + 1); }
    }
  }

  static void write_saved(vector_t<char>* out) {
    if (!docking_on()) { return; }
    saved.resize(0);
    for (dock_node_t* node : gui_context->dock_nodes) {
      if (node->is_root_node()) { save_node((node_t*)node, 0); }
    }
    int deepest = 0;
    for (const saved_node_t& n : saved) { deepest = max_of(deepest, n.depth); }
    append_f(out, "[Docking][Data]\n");
    for (const saved_node_t& n : saved) {
      append_f(out, "%*s%s%*s", n.depth * 2, "", (n.flags & dock_space) ? "DockSpace" : "DockNode ", (deepest - n.depth) * 2, "");
      append_f(out, " ID=0x%08X", n.id);
      if (n.parent) { append_f(out, " Parent=0x%08X SizeRef=%d,%d", n.parent, n.size_ref[0], n.size_ref[1]); }
      else {
        if (n.window) { append_f(out, " Window=0x%08X", n.window); }
        append_f(out, " Pos=%d,%d Size=%d,%d", n.pos[0], n.pos[1], n.size[0], n.size[1]);
      }
      if (n.axis != axis_none) { append_f(out, " Split=%c", n.axis == axis_x ? 'X' : 'Y'); }
      for (const auto& f : flag_names) {
        if (n.flags & f.flag) { append_f(out, " %s=1", f.name); }
      }
      if (n.selected) { append_f(out, " Selected=0x%08X", n.selected); }
      append_f(out, "\n");
    }
    append_f(out, "\n");
  }

  void dock_startup() { add_settings_part({"Docking", clear_saved, open_saved, read_line, write_saved, apply_saved}); }

  void dock_shutdown() {
    clear_nodes(false);
    requests.clear();
    saved.clear();
    holes.clear();
    first_conds.clear();
  }
}
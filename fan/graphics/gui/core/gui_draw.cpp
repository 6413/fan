// Shapes, letters, colours and the small drawings the widgets share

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
#include <initializer_list>

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

  draw_list_shared_data_t::draw_list_shared_data_t() { memset((void*)this, 0, sizeof(*this)); }
  void draw_list_shared_data_t::set_circle_tessellation_max_error(float max_error) { circle_segment_max_error = max_error; }

  //------------------------------------------------------- commands

  static bool same_header(const draw_cmd_t& cmd, const fan::vec4& clip, texture_id_t texture) {
    return cmd.texture_id == texture && memcmp(&cmd.clip_rect, &clip, sizeof(clip)) == 0;
  }
  static bool is_empty(const draw_cmd_t& cmd) { return cmd.elem_count == 0 && cmd.user_callback == NULL; }

  void draw_list_t::_ResetForNewFrame() {
    if (_Splitter._Count > 1) { _Splitter.merge(this); }
    cmd_buffer.resize(0);
    shapes.resize(0);
    flags = _Data->initial_flags;
    memset((void*)&_CmdHeader, 0, sizeof(_CmdHeader));
    _ClipRectStack.resize(0);
    _TextureIdStack.resize(0);
    _Path.resize(0);
    _LetterFlags = 0;
    _Splitter.clear();
    cmd_buffer.push_back(draw_cmd_t());
  }

  void draw_list_t::_ClearFreeMemory() {
    cmd_buffer.clear();
    shapes.clear();
    flags = draw_list_flags_none;
    _ClipRectStack.clear();
    _TextureIdStack.clear();
    _Path.clear();
    _Splitter.clear_free_memory();
  }

  void draw_list_t::add_draw_cmd() {
    draw_cmd_t cmd;
    cmd.clip_rect = _CmdHeader.clip_rect;
    cmd.texture_id = _CmdHeader.texture_id;
    cmd.first_shape = shapes.size;
    cmd_buffer.push_back(cmd);
  }

  void draw_list_t::_PopUnusedDrawCmd() {
    while (cmd_buffer.size > 0 && is_empty(cmd_buffer.back())) { cmd_buffer.pop_back(); }
  }

  void draw_list_t::_TryMergeDrawCmds() {
    if (cmd_buffer.size < 2) { return; }
    draw_cmd_t& now = cmd_buffer.back();
    draw_cmd_t& before = cmd_buffer[cmd_buffer.size - 2];
    if (same_header(now, before.clip_rect, before.texture_id) && before.first_shape + before.elem_count == now.first_shape &&
        !now.user_callback && !before.user_callback) {
      before.elem_count += now.elem_count;
      cmd_buffer.pop_back();
    }
  }

  void draw_list_t::_OnChangedHeader() {
    draw_cmd_t& now = cmd_buffer.back();
    if (!is_empty(now)) {
      if (now.user_callback || !same_header(now, _CmdHeader.clip_rect, _CmdHeader.texture_id)) { add_draw_cmd(); }
      return;
    }
    now.clip_rect = _CmdHeader.clip_rect;
    now.texture_id = _CmdHeader.texture_id;
    _TryMergeDrawCmds();
  }

  void draw_list_t::push_clip_rect(const fan::vec2& cr_min, const fan::vec2& cr_max, bool intersect_with_current_clip_rect) {
    fan::vec4 cr(cr_min.x, cr_min.y, cr_max.x, cr_max.y);
    if (intersect_with_current_clip_rect) {
      const fan::vec4& now = _CmdHeader.clip_rect;
      cr = fan::vec4(max_of(cr.x, now.x), max_of(cr.y, now.y), min_of(cr.z, now.z), min_of(cr.w, now.w));
    }
    cr.z = max_of(cr.x, cr.z);
    cr.w = max_of(cr.y, cr.w);
    _ClipRectStack.push_back(cr);
    _CmdHeader.clip_rect = cr;
    _OnChangedHeader();
  }

  void draw_list_t::push_clip_rect_full_screen() {
    push_clip_rect(fan::vec2(_Data->clip_rect_fullscreen.x, _Data->clip_rect_fullscreen.y),
      fan::vec2(_Data->clip_rect_fullscreen.z, _Data->clip_rect_fullscreen.w));
  }

  void draw_list_t::pop_clip_rect() {
    _ClipRectStack.pop_back();
    _CmdHeader.clip_rect = _ClipRectStack.size == 0 ? _Data->clip_rect_fullscreen : _ClipRectStack.back();
    _OnChangedHeader();
  }

  void draw_list_t::push_texture_id(texture_id_t texture_id) {
    _TextureIdStack.push_back(texture_id);
    _CmdHeader.texture_id = texture_id;
    _OnChangedHeader();
  }

  void draw_list_t::_SetTextureID(texture_id_t texture_id) {
    _CmdHeader.texture_id = texture_id;
    _OnChangedHeader();
  }

  void draw_list_t::pop_texture_id() {
    _TextureIdStack.pop_back();
    _CmdHeader.texture_id = _TextureIdStack.size == 0 ? (texture_id_t)0 : _TextureIdStack.back();
    _OnChangedHeader();
  }

  //------------------------------------------------------- lines

  // half the angle's normal at a corner, as long as the line's side needs it. Very sharp corners are cut off
  static fan::vec2 corner_normal(const fan::vec2& a, const fan::vec2& b) {
    fan::vec2 middle((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
    float length = middle.x * middle.x + middle.y * middle.y;
    if (length < 0.000001f) { return middle; }
    float times = min_of(1.0f / length, 100.0f);
    return fan::vec2(middle.x * times, middle.y * times);
  }

  static fan::vec2 edge_normal(const fan::vec2& from, const fan::vec2& to) {
    fan::vec2 d(to.x - from.x, to.y - from.y);
    float length = d.x * d.x + d.y * d.y;
    if (length <= 0.0f) { return fan::vec2(0, 0); }
    float times = rsqrt(length);
    return fan::vec2(d.y * times, -d.x * times);
  }

  void draw_list_t::add_polyline(
    const fan::vec2* points, const int count, std::uint32_t col, draw_flags_t flags, float thickness) {
    if (count < 2 || (col & col32_a_mask) == 0) { return; }
    const bool closed = (flags & draw_flags_closed) != 0;
    const int pieces = closed ? count : count - 1;
    const float half = max_of(thickness, 1.0f) * 0.5f, side = half + 0.5f;

    _Data->temp_buffer.reserve(pieces + 1);
    fan::vec2* normals = _Data->temp_buffer.data;
    fan::vec2 last(0, 0);
    for (int i = 0; i < pieces; i++) {
      fan::vec2 n = edge_normal(points[i], points[i + 1 == count ? 0 : i + 1]);
      last = normals[i] = n.x == 0.0f && n.y == 0.0f ? last : n; // the same point twice
    }
    shapes.reserve(shapes.size + pieces > shapes.capacity ? shapes._grow_capacity(shapes.size + pieces) : 0);
    fan::vec2 from = closed ? corner_normal(normals[pieces - 1], normals[0]) : normals[0];
    for (int i = 0; i < pieces; i++) {
      const fan::vec2& a = points[i];
      const fan::vec2& b = points[i + 1 == count ? 0 : i + 1];
      fan::vec2 to = i + 1 < pieces ? corner_normal(normals[i], normals[i + 1])
                     : closed       ? corner_normal(normals[i], normals[0])
                                    : normals[i];
      draw_shape_t* s = add_shape(draw_shape_line, col);
      s->p[0] = fan::vec2(a.x - from.x * side, a.y - from.y * side);
      s->p[1] = fan::vec2(a.x + from.x * side, a.y + from.y * side);
      s->p[2] = fan::vec2(b.x - to.x * side, b.y - to.y * side);
      s->p[3] = fan::vec2(b.x + to.x * side, b.y + to.y * side);
      s->uv = fan::vec4(side, half, 0, 0);
      s->col2 = col;
      from = to;
    }
  }

  void draw_list_t::add_line(const fan::vec2& p1, const fan::vec2& p2, std::uint32_t col, float thickness) {
    const fan::vec2 points[] = {fan::vec2(p1.x + 0.5f, p1.y + 0.5f), fan::vec2(p2.x + 0.5f, p2.y + 0.5f)};
    add_polyline(points, 2, col, 0, thickness);
  }

  //------------------------------------------------------- filled polygons

  void draw_list_t::add_triangle_filled_multi_color(
    const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col1, std::uint32_t col2, std::uint32_t col3) {
    draw_shape_t* s = add_shape(draw_shape_triangle, col1);
    s->p[0] = p1;
    s->p[1] = p2;
    s->p[2] = p3;
    s->col2 = col2;
    s->col3 = col3;
  }

  static float turn(const fan::vec2& a, const fan::vec2& b, const fan::vec2& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  }

  // the inside a half pixel in, around it an edge that fades out
  void draw_list_t::_FillPoly(const fan::vec2* points, int count, std::uint32_t col, bool concave) {
    if (count < 3 || (col & col32_a_mask) == 0) { return; }
    const std::uint32_t none = col & ~col32_a_mask;
    _Data->temp_buffer.reserve(count * 3);
    fan::vec2 *normals = _Data->temp_buffer.data, *inner = normals + count, *outer = inner + count;
    float around = 0.0f;
    for (int i = 0; i < count; i++) {
      const fan::vec2 &a = points[i], &b = points[i + 1 == count ? 0 : i + 1];
      around += a.x * b.y - b.x * a.y;
      normals[i] = edge_normal(a, b);
    }
    const float half = concave && around < 0.0f ? -0.5f : 0.5f;
    for (int i = 0; i < count; i++) {
      fan::vec2 n = corner_normal(normals[i == 0 ? count - 1 : i - 1], normals[i]);
      inner[i] = fan::vec2(points[i].x - n.x * half, points[i].y - n.y * half);
      outer[i] = fan::vec2(points[i].x + n.x * half, points[i].y + n.y * half);
    }
    for (int i = 0; i < count; i++) {
      int next = i + 1 == count ? 0 : i + 1;
      add_triangle_filled_multi_color(inner[i], outer[i], outer[next], col, none, none);
      add_triangle_filled_multi_color(inner[i], outer[next], inner[next], col, none, col);
    }
    if (!concave) {
      for (int i = 2; i < count; i++) { add_triangle_filled_multi_color(inner[0], inner[i - 1], inner[i], col, col, col); }
      return;
    }
    // corners that nothing else is in are cut off one by one
    vector_t<int> left;
    left.resize(count);
    for (int i = 0; i < count; i++) { left[i] = i; }
    for (int i = 0, tried = 0; left.size > 3 && tried <= left.size;) {
      int n = left.size;
      i %= n;
      const fan::vec2 &a = inner[left[(i + n - 1) % n]], &b = inner[left[i]], &c = inner[left[(i + 1) % n]];
      bool ear = turn(a, b, c) * half > 0.0f;
      for (int k = 2; ear && k < n - 1; k++) {
        const fan::vec2& p = inner[left[(i + k) % n]];
        ear = !(turn(a, b, p) * half >= 0.0f && turn(b, c, p) * half >= 0.0f && turn(c, a, p) * half >= 0.0f);
      }
      if (ear) {
        add_triangle_filled_multi_color(a, b, c, col, col, col);
        left.erase(left.data + i);
        tried = 0;
      }
      else {
        i++;
        tried++;
      }
    }
    if (left.size == 3) { add_triangle_filled_multi_color(inner[left[0]], inner[left[1]], inner[left[2]], col, col, col); }
  }
  void draw_list_t::add_convex_poly_filled(const fan::vec2* points, const int count, std::uint32_t col) {
    _FillPoly(points, count, col, false);
  }
  void draw_list_t::add_concave_poly_filled(const fan::vec2* points, const int count, std::uint32_t col) {
    _FillPoly(points, count, col, true);
  }

  //------------------------------------------------------- paths

  int draw_list_t::_CalcCircleAutoSegmentCount(float radius) const {
    float error = _Data->circle_segment_max_error > 0.0f ? _Data->circle_segment_max_error : 0.3f;
    int count = (int)ceil(pi / std::acos(1.0f - min_of(error, radius) / max_of(radius, 0.01f)));
    return clamp_of((count + 1) / 2 * 2, 4, 512);
  }

  void draw_list_t::path_elliptical_arc_to(
    const fan::vec2& center, const fan::vec2& radius, float rot, float a_min, float a_max, int num_segments) {
    if (num_segments <= 0) {
      num_segments =
        max_of((int)ceil(_CalcCircleAutoSegmentCount(max_of(radius.x, radius.y)) * std::fabs(a_max - a_min) / (pi * 2.0f)), 1);
    }
    const float c = std::cos(rot), s = std::sin(rot);
    _Path.reserve(_Path.size + num_segments + 1);
    for (int i = 0; i <= num_segments; i++) {
      const float a = a_min + (a_max - a_min) * i / num_segments;
      const float x = std::cos(a) * radius.x, y = std::sin(a) * radius.y;
      _Path.push_back(fan::vec2(center.x + x * c - y * s, center.y + x * s + y * c));
    }
  }
  void draw_list_t::path_arc_to(const fan::vec2& center, float radius, float a_min, float a_max, int num_segments) {
    if (radius < 0.5f) { _Path.push_back(center); }
    else { path_elliptical_arc_to(center, fan::vec2(radius, radius), 0.0f, a_min, a_max, num_segments); }
  }
  void draw_list_t::path_arc_to_fast(const fan::vec2& center, float radius, int a_min_of_12, int a_max_of_12) {
    path_arc_to(center, radius, a_min_of_12 * pi / 6.0f, a_max_of_12 * pi / 6.0f);
  }

  fan::vec2 bezier_quadratic_calc(const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, float t) {
    const float u = 1.0f - t, a = u * u, b = 2 * u * t, c = t * t;
    return fan::vec2(a * p1.x + b * p2.x + c * p3.x, a * p1.y + b * p2.y + c * p3.y);
  }

  static float distance(const fan::vec2& a, const fan::vec2& b) {
    return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
  }

  void draw_list_t::path_bezier_quadratic_curve_to(const fan::vec2& p2, const fan::vec2& p3, int num_segments) {
    const fan::vec2 p1 = _Path.back();
    if (num_segments <= 0) { num_segments = clamp_of((int)(std::sqrt(distance(p1, p2) + distance(p2, p3)) * 1.5f), 8, 96); }
    for (int i = 1; i <= num_segments; i++) { _Path.push_back(bezier_quadratic_calc(p1, p2, p3, (float)i / num_segments)); }
  }
  void draw_list_t::add_bezier_quadratic(
    const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col, float thickness, int num_segments) {
    path_line_to(p1);
    path_bezier_quadratic_curve_to(p2, p3, num_segments);
    path_stroke(col, 0, thickness);
  }

  //------------------------------------------------------- boxes and circles

  // which corners as four bits, and the radius they can have in this box
  static std::uint32_t round_corners(const fan::vec2& a, const fan::vec2& b, draw_flags_t flags, float* rounding) {
    if ((flags & draw_flags_round_corners_mask) == 0) { flags |= draw_flags_round_corners_all; }
    const std::uint32_t corners = (flags >> 4) & 15;
    const bool across = (corners & 3) == 3 || (corners & 12) == 12, down = (corners & 5) == 5 || (corners & 10) == 10;
    *rounding =
      min_of(*rounding, min_of(std::fabs(b.x - a.x) * (across ? 0.5f : 1.0f), std::fabs(b.y - a.y) * (down ? 0.5f : 1.0f)));
    return *rounding < 0.5f ? 0 : corners;
  }

  void draw_list_t::path_rect(const fan::vec2& a, const fan::vec2& b, float rounding, draw_flags_t flags) {
    const std::uint32_t corners = round_corners(a, b, flags, &rounding);
    const float tl = corners & 1 ? rounding : 0, tr = corners & 2 ? rounding : 0, bl = corners & 4 ? rounding : 0,
                br = corners & 8 ? rounding : 0;
    path_arc_to_fast(fan::vec2(a.x + tl, a.y + tl), tl, 6, 9);
    path_arc_to_fast(fan::vec2(b.x - tr, a.y + tr), tr, 9, 12);
    path_arc_to_fast(fan::vec2(b.x - br, b.y - br), br, 0, 3);
    path_arc_to_fast(fan::vec2(a.x + bl, b.y - bl), bl, 3, 6);
  }

  void draw_list_t::add_rect(
    const fan::vec2& p_min, const fan::vec2& p_max, std::uint32_t col, float rounding, draw_flags_t flags, float thickness) {
    if ((col & col32_a_mask) == 0) { return; }
    draw_shape_t* s = add_shape(draw_shape_round_box, col);
    s->p[0] = fan::vec2(p_min.x + 0.5f, p_min.y + 0.5f); // the middle of the line
    s->p[1] = fan::vec2(p_max.x - 0.5f, p_max.y - 0.5f);
    s->kind |= round_corners(s->p[0], s->p[1], flags, &rounding) << draw_shape_corners;
    s->p[2] = fan::vec2(rounding, max_of(thickness, 1.0f));
  }

  void draw_list_t::add_rect_filled(
    const fan::vec2& p_min, const fan::vec2& p_max, std::uint32_t col, float rounding, draw_flags_t flags) {
    if ((col & col32_a_mask) == 0) { return; }
    const std::uint32_t corners = rounding < 0.5f ? 0 : round_corners(p_min, p_max, flags, &rounding);
    draw_shape_t* s = add_shape(corners ? draw_shape_round_box | corners << draw_shape_corners : draw_shape_box, col);
    s->p[0] = p_min;
    s->p[1] = p_max;
    s->p[2] = fan::vec2(rounding, 0.0f);
  }

  void draw_list_t::add_rect_filled_multi_color(const fan::vec2& a, const fan::vec2& c, std::uint32_t upr_left,
    std::uint32_t upr_right, std::uint32_t bot_right, std::uint32_t bot_left) {
    if (((upr_left | upr_right | bot_right | bot_left) & col32_a_mask) == 0) { return; }
    add_triangle_filled_multi_color(a, fan::vec2(c.x, a.y), c, upr_left, upr_right, bot_right);
    add_triangle_filled_multi_color(a, c, fan::vec2(a.x, c.y), upr_left, bot_right, bot_left);
  }

  void draw_list_t::add_circle(const fan::vec2& center, float radius, std::uint32_t col, int num_segments, float thickness) {
    if (radius < 0.5f) { return; }
    if (num_segments > 0 && num_segments < 12) { return add_ngon(center, radius, col, num_segments, thickness); }
    add_rect(fan::vec2(center.x - radius, center.y - radius), fan::vec2(center.x + radius, center.y + radius), col, radius, 0,
      thickness);
  }
  void draw_list_t::add_circle_filled(const fan::vec2& center, float radius, std::uint32_t col, int num_segments) {
    if (radius < 0.5f) { return; }
    if (num_segments > 0 && num_segments < 12) { return add_ngon_filled(center, radius, col, num_segments); }
    add_rect_filled(
      fan::vec2(center.x - radius, center.y - radius), fan::vec2(center.x + radius, center.y + radius), col, radius);
  }
  void draw_list_t::add_soft_spot(const fan::vec2& center, const fan::vec2& radius, std::uint32_t col) {
    draw_shape_t* s = add_shape(draw_shape_soft_spot, col);
    s->p[0] = fan::vec2(center.x - radius.x, center.y - radius.y);
    s->p[1] = fan::vec2(center.x + radius.x, center.y + radius.y);
    s->p[2] = fan::vec2(0.0f, 0.0f);
  }
  void draw_list_t::add_ngon(const fan::vec2& center, float radius, std::uint32_t col, int num_segments, float thickness) {
    if (num_segments <= 2) { return; }
    path_arc_to(center, radius - 0.5f, 0.0f, pi * 2.0f * (num_segments - 1) / num_segments, num_segments - 1);
    path_stroke(col, draw_flags_closed, thickness);
  }
  void draw_list_t::add_ngon_filled(const fan::vec2& center, float radius, std::uint32_t col, int num_segments) {
    if (num_segments <= 2) { return; }
    path_arc_to(center, radius, 0.0f, pi * 2.0f * (num_segments - 1) / num_segments, num_segments - 1);
    path_fill_convex(col);
  }
  void draw_list_t::add_triangle(
    const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col, float thickness) {
    const fan::vec2 points[] = {p1, p2, p3};
    add_polyline(points, 3, col, draw_flags_closed, thickness);
  }
  void draw_list_t::add_triangle_filled(const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3, std::uint32_t col) {
    const fan::vec2 points[] = {p1, p2, p3};
    add_convex_poly_filled(points, 3, col);
  }

  //------------------------------------------------------- pictures

  void draw_list_t::add_image(texture_id_t texture, const fan::vec2& p_min, const fan::vec2& p_max, const fan::vec2& uv_min,
    const fan::vec2& uv_max, std::uint32_t col) {
    if ((col & col32_a_mask) == 0) { return; }
    const bool other = texture != _CmdHeader.texture_id;
    if (other) { push_texture_id(texture); }
    add_image_shape(p_min, p_max, fan::vec4(uv_min.x, uv_min.y, uv_max.x, uv_max.y), col);
    if (other) { pop_texture_id(); }
  }

  void draw_list_t::add_image_quad(texture_id_t texture, const fan::vec2& p1, const fan::vec2& p2, const fan::vec2& p3,
    const fan::vec2& p4, const fan::vec2& uv1, const fan::vec2& uv2, const fan::vec2& uv3, const fan::vec2& uv4,
    std::uint32_t col) {
    if ((col & col32_a_mask) == 0) { return; }
    const bool other = texture != _CmdHeader.texture_id;
    if (other) { push_texture_id(texture); }
    for (int i = 0; i < 2; i++) {
      draw_shape_t* s = add_shape(draw_shape_triangle | draw_shape_textured, col);
      s->col2 = s->col3 = col;
      s->p[0] = p1;
      s->p[1] = i ? p3 : p2;
      s->p[2] = i ? p4 : p3;
      const fan::vec2 &b = i ? uv3 : uv2, &c = i ? uv4 : uv3;
      s->p[3] = uv1;
      s->uv = fan::vec4(b.x, b.y, c.x, c.y);
    }
    if (other) { pop_texture_id(); }
  }

  void draw_list_t::add_image_rounded(texture_id_t texture, const fan::vec2& p_min, const fan::vec2& p_max,
    const fan::vec2& uv_min, const fan::vec2& uv_max, std::uint32_t col, float rounding, draw_flags_t flags) {
    if ((col & col32_a_mask) == 0) { return; }
    const std::uint32_t corners = rounding < 0.5f ? 0 : round_corners(p_min, p_max, flags, &rounding);
    if (corners == 0) { return add_image(texture, p_min, p_max, uv_min, uv_max, col); }
    const bool other = texture != _CmdHeader.texture_id;
    if (other) { push_texture_id(texture); }
    draw_shape_t* s = add_shape(draw_shape_round_image | draw_shape_textured | corners << draw_shape_corners, col);
    s->p[0] = p_min;
    s->p[1] = p_max;
    s->p[2] = fan::vec2(rounding, 0.0f);
    s->uv = fan::vec4(uv_min.x, uv_min.y, uv_max.x, uv_max.y);
    if (other) { pop_texture_id(); }
  }

  //------------------------------------------------------- shapes changed afterwards

  static std::uint32_t fade(std::uint32_t col, float alpha) {
    return (col & ~col32_a_mask) | ((std::uint32_t)((col >> col32_a_shift) * alpha) << col32_a_shift);
  }

  void draw_list_t::fade_shapes(int first, float alpha) {
    for (int i = first; i < shapes.size; i++) {
      draw_shape_t& s = shapes.data[i];
      s.col = fade(s.col, alpha);
      s.col2 = fade(s.col2, alpha);
      s.col3 = fade(s.col3, alpha);
    }
  }

  void draw_list_t::rotate_shapes(int first, const fan::vec2& pivot_in, float cos_a, float sin_a, const fan::vec2& pivot_out) {
    for (int i = first; i < shapes.size; i++) {
      draw_shape_t& s = shapes.data[i];
      const int points = (s.kind & draw_shape_kind_mask) == draw_shape_triangle ? 3 : 4;
      for (int k = 0; k < points; k++) {
        const float x = s.p[k].x - pivot_in.x, y = s.p[k].y - pivot_in.y;
        s.p[k] = fan::vec2(x * cos_a - y * sin_a + pivot_out.x, x * sin_a + y * cos_a + pivot_out.y);
      }
    }
  }

  //------------------------------------------------------- layers

  void draw_list_splitter_t::clear_free_memory() {
    for (int i = 0; i < _Channels.size; i++) {
      if (i == _Current) {
        memset((void*)&_Channels[i], 0, sizeof(_Channels[i])); // the list itself has these
      }
      _Channels[i]._CmdBuffer.clear();
      _Channels[i]._Shapes.clear();
    }
    _Current = 0;
    _Count = 1;
    _Channels.clear();
  }

  void draw_list_splitter_t::split(draw_list_t*, int channels_count) {
    const int before = _Channels.size;
    if (before < channels_count) {
      _Channels.reserve(channels_count);
      _Channels.resize(channels_count);
      memset((void*)(_Channels.data + before), 0, sizeof(draw_channel_t) * (channels_count - before));
    }
    _Count = channels_count;
    memset((void*)&_Channels[0], 0, sizeof(draw_channel_t));
    for (int i = 1; i < channels_count; i++) {
      _Channels[i]._CmdBuffer.resize(0);
      _Channels[i]._Shapes.resize(0);
    }
  }

  static void check_last_command(draw_list_t* list) {
    if (list->cmd_buffer.size == 0 || list->cmd_buffer.back().user_callback) { return list->add_draw_cmd(); }
    draw_cmd_t& last = list->cmd_buffer.back();
    if (last.elem_count == 0) {
      last.clip_rect = list->_CmdHeader.clip_rect;
      last.texture_id = list->_CmdHeader.texture_id;
    }
    else if (!same_header(last, list->_CmdHeader.clip_rect, list->_CmdHeader.texture_id)) { list->add_draw_cmd(); }
  }

  void draw_list_splitter_t::merge(draw_list_t* list) {
    if (_Count <= 1) { return; }
    set_current_channel(list, 0);
    list->_PopUnusedDrawCmd();
    int commands = list->cmd_buffer.size, shapes = list->shapes.size;
    for (int i = 1; i < _Count; i++) {
      commands += _Channels[i]._CmdBuffer.size;
      shapes += _Channels[i]._Shapes.size;
    }
    list->cmd_buffer.reserve(commands + 1);
    list->shapes.reserve(shapes);
    for (int i = 1; i < _Count; i++) {
      draw_channel_t& ch = _Channels[i];
      const int offset = list->shapes.size;
      for (draw_cmd_t cmd : ch._CmdBuffer) {
        if (is_empty(cmd)) { continue; }
        cmd.first_shape += offset;
        list->cmd_buffer.push_back(cmd);
        list->_TryMergeDrawCmds();
      }
      if (ch._Shapes.size > 0) {
        memcpy((void*)(list->shapes.data + offset), ch._Shapes.data, ch._Shapes.size_in_bytes());
        list->shapes.size += ch._Shapes.size;
      }
    }
    check_last_command(list);
    _Count = 1;
  }

  void draw_list_splitter_t::set_current_channel(draw_list_t* list, int idx) {
    if (_Current == idx) { return; }
    memcpy((void*)&_Channels[_Current]._CmdBuffer, &list->cmd_buffer, sizeof(list->cmd_buffer));
    memcpy((void*)&_Channels[_Current]._Shapes, &list->shapes, sizeof(list->shapes));
    _Current = idx;
    memcpy((void*)&list->cmd_buffer, &_Channels[idx]._CmdBuffer, sizeof(list->cmd_buffer));
    memcpy((void*)&list->shapes, &_Channels[idx]._Shapes, sizeof(list->shapes));
    check_last_command(list);
  }

  //------------------------------------------------------- the whole frame

  void draw_data_t::clear() {
    valid = false;
    cmd_lists_count = total_shapes = 0;
    cmd_lists.resize(0);
    display_pos = DisplaySize = framebuffer_scale = fan::vec2(0.0f, 0.0f);
    owner_viewport = NULL;
  }

  void add_draw_list_to_draw_data_ex(draw_data_t* draw_data, vector_t<draw_list_t*>* out_list, draw_list_t* draw_list) {
    if (draw_list->cmd_buffer.size == 0 || (draw_list->cmd_buffer.size == 1 && is_empty(draw_list->cmd_buffer[0]))) { return; }
    out_list->push_back(draw_list);
    draw_data->cmd_lists_count++;
    draw_data->total_shapes += draw_list->shapes.size;
  }

  //------------------------------------------------------- text

  static float g_text_outline_thickness = 0.0f;
  static std::uint32_t g_text_outline_color = col32(0, 0, 0, 255);
  // fan: the atlas has subpixel glyphs (the backend draws them per colour): an outline's vertices get u + 2, which the
  // backend's subpixel shader takes as "grey coverage", so the outline has no colour fringes
  static bool g_text_subpixel = false;
  void set_text_subpixel(bool enabled) { g_text_subpixel = enabled; }

  void copy_shapes(draw_shape_t* to, const draw_list_t* list, const draw_data_t* data) {
    if (list->shapes.size == 0) { return; }
    const fan::vec2 scale = data->framebuffer_scale, off = data->display_pos;
    if (scale.x == 1.0f && scale.y == 1.0f) {
      memcpy((void*)to, list->shapes.data, (size_t)list->shapes.size_in_bytes());
      return;
    }
    // On a zoomed page a letter's place falls between the screen's pixels and it would be blurred over them: one made
    // for this zoom is moved to whole pixels, resized ones stay
    for (draw_shape_t shape : list->shapes) {
      if ((shape.kind & (draw_shape_kind_mask | draw_shape_letter)) == (draw_shape_image | draw_shape_letter) &&
          shape.p[1].y == shape.p[0].y && shape.p[2].x == shape.p[0].x) { // not turned
        const fan::vec2 size(shape.uv.z - shape.uv.x, shape.uv.w - shape.uv.y);
        const fan::vec2 from = (shape.p[0] - off) * scale, end = (shape.p[3] - off) * scale;
        if (std::fabs(end.x - from.x - size.x) <= 0.1f && std::fabs(end.y - from.y - size.y) <= 0.1f) {
          const fan::vec2 pixel(std::floor(from.x + 0.5f), std::floor(from.y + 0.5f));
          const fan::vec2 a = pixel / scale + off, b = (pixel + size) / scale + off;
          shape.p[0] = a;
          shape.p[1] = fan::vec2(b.x, a.y);
          shape.p[2] = fan::vec2(a.x, b.y);
          shape.p[3] = b;
        }
      }
      *to++ = shape;
    }
  }
  // fan: a shadow (one soft copy down right) instead of the ring around the letters
  static bool g_text_outline_shadow = false;
  void set_text_outline_shadow(bool shadow) { g_text_outline_shadow = shadow; }
  // fan: no outline while above 0: text on a solid field (a button, a slider, a tab) reads without one, and a dark ring
  // that small filled the letters in
  static int g_text_outline_off = 0;
  void push_text_outline_off() { g_text_outline_off++; }
  void pop_text_outline_off() { g_text_outline_off--; }

  void set_text_outline(float thickness, std::uint32_t color) {
    g_text_outline_thickness = thickness;
    g_text_outline_color = color;
  }

  void draw_list_t::add_text(font_t* font, float font_size, const fan::vec2& pos, std::uint32_t col, const char* text_begin,
    const char* text_end, float wrap_width, const fan::vec4* cpu_fine_clip_rect) {
    if ((col & col32_a_mask) == 0) { return; }

    // Accept null ranges
    if (text_begin == text_end || text_begin[0] == 0) { return; }
    if (text_end == NULL) { text_end = text_begin + strlen(text_begin); }

    // Pull default font/size from the shared ImDrawListSharedData instance
    if (font == NULL) { font = _Data->font; }
    if (font_size == 0.0f) { font_size = _Data->font_size; }

    fan::vec4 clip_rect = _CmdHeader.clip_rect;
    if (cpu_fine_clip_rect) {
      clip_rect.x = max_of(clip_rect.x, cpu_fine_clip_rect->x);
      clip_rect.y = max_of(clip_rect.y, cpu_fine_clip_rect->y);
      clip_rect.z = min_of(clip_rect.z, cpu_fine_clip_rect->z);
      clip_rect.w = min_of(clip_rect.w, cpu_fine_clip_rect->w);
    }
    // fan: the outline first, the text over it. Light text only: a dark one (on a light field) needs none
    if (g_text_outline_thickness > 0.0f && g_text_outline_off == 0) {
      float r = ((col >> col32_r_shift) & 0xFF) / 255.0f, g = ((col >> col32_g_shift) & 0xFF) / 255.0f,
            b = ((col >> col32_b_shift) & 0xFF) / 255.0f;
      if (r * 0.3f + g * 0.59f + b * 0.11f > 0.35f) {
        unsigned int text_alpha = (col >> col32_a_shift) & 0xFF;
        unsigned int outline_alpha = ((g_text_outline_color >> col32_a_shift) & 0xFF) * text_alpha / 255;
        std::uint32_t outline = (g_text_outline_color & ~col32_a_mask) | (outline_alpha << col32_a_shift);
        // whole pixels: RenderText truncates the position, 0.7 to one side and -0.7 to the other made a lopsided
        // outline. Soft: the sides at about half strength, the diagonals lighter still to round the corners. A
        // full ring that dark filled small letters in
        const float t = max_of(1.0f, round(g_text_outline_thickness));
        auto with_alpha = [&](unsigned int a) { return (g_text_outline_color & ~col32_a_mask) | (a << col32_a_shift); };
        _LetterFlags = draw_shape_grey;
        if (outline_alpha > 0 && g_text_outline_shadow) {
          // a shadow: one copy a pixel down and right, a fainter one past it
          font->render_text(this, font_size, fan::vec2(pos.x + t, pos.y + t), with_alpha(outline_alpha * 3 / 4), clip_rect,
            text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
          font->render_text(this, font_size, fan::vec2(pos.x + t + 1.0f, pos.y + t + 1.0f), with_alpha(outline_alpha / 4),
            clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
        }
        else if (outline_alpha > 0) {
          std::uint32_t side = with_alpha(outline_alpha * 11 / 20), diagonal = with_alpha(outline_alpha * 3 / 10);
          const fan::vec2 offsets[8] = {fan::vec2(-t, 0), fan::vec2(t, 0), fan::vec2(0, -t), fan::vec2(0, t), fan::vec2(-t, -t),
            fan::vec2(t, -t), fan::vec2(-t, t), fan::vec2(t, t)};
          for (int i = 0; i < 8; i++) {
            font->render_text(this, font_size, fan::vec2(pos.x + offsets[i].x, pos.y + offsets[i].y), i < 4 ? side : diagonal,
              clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
          }
        }
        _LetterFlags = 0;
      }
    }
    font->render_text(this, font_size, pos, col, clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
  }

  void draw_list_t::add_text(const fan::vec2& pos, std::uint32_t col, const char* text_begin, const char* text_end) {
    add_text(NULL, 0.0f, pos, col, text_begin, text_end);
  }

  std::uint32_t* font_atlas_t::place(int width, int height, int* x, int* y) {
    if (width > this->width || full) { return NULL; }
    // the lowest row it fits in without wasting a third of it
    row_t* row = NULL;
    for (row_t& r : rows) {
      if (r.height >= height && r.height <= height + height / 3 + 2 && r.X + width <= this->width &&
          (!row || r.height < row->height)) {
        row = &r;
      }
    }
    if (!row) {
      const int top = rows.size ? rows.back().Y + rows.back().height : 0;
      int tall = max_of(this->height, 512);
      while (tall < top + height) { tall *= 2; }
      if (tall > max_height) {
        full = true;
        return NULL;
      }
      if (tall != this->height) {
        std::uint32_t* larger = (std::uint32_t*)allocate((size_t)tall * this->width * 4);
        memset(larger, 0, (size_t)tall * this->width * 4);
        if (pixels) { memcpy(larger, pixels, (size_t)this->height * this->width * 4); }
        release(pixels);
        pixels = larger;
        this->height = tall;
      }
      row_t added = {top, height, 0};
      rows.push_back(added);
      row = &rows.back();
    }
    *x = row->X;
    *y = row->Y;
    row->X += width;
    if (dirty_max_x <= dirty_min_x) {
      dirty_min_x = this->width;
      dirty_min_y = max_height;
      dirty_max_x = dirty_max_y = 0;
    }
    dirty_min_x = min_of(dirty_min_x, *x);
    dirty_min_y = min_of(dirty_min_y, *y);
    dirty_max_x = max_of(dirty_max_x, *x + width);
    dirty_max_y = max_of(dirty_max_y, *y + height);
    return pixels + (size_t)*y * this->width + *x;
  }

  void font_atlas_t::forget_letters() {
    for (font_t* font : Fonts) { font->forget(); }
    rows.resize(0);
    if (pixels) { memset(pixels, 0, (size_t)height * width * 4); }
    dirty_min_x = dirty_min_y = 0;
    dirty_max_x = width;
    dirty_max_y = height;
    full = false;
    generation++;
  }

  void font_t::forget() {
    for (std::uint16_t*& page : pages) {
      if (page) { release(page); }
      page = NULL;
    }
    glyphs.resize(0);
  }

  // 0x8000 is set for a character no font has: it is drawn as ?
  const font_glyph_t* font_t::load(code_t c) {
    if (c >= 0x20000) { c = '?'; }
    if (!pages[c >> 8]) {
      pages[c >> 8] = (std::uint16_t*)allocate(256 * sizeof(std::uint16_t));
      memset(pages[c >> 8], 0, 256 * sizeof(std::uint16_t));
    }
    std::uint16_t& index = pages[c >> 8][c & 255];
    if (index) { return &glyphs[(index & 0x7FFF) - 1]; }

    font_glyph_t glyph;
    memset(&glyph, 0, sizeof(glyph));
    glyph.codepoint = c;
    if (c == '\t') { glyph.advance_x = get_char_advance(' ') * 4.0f; }
    else if (c >= 32 && !(container_atlas && container_atlas->load_glyph && container_atlas->load_glyph(this, c, &glyph))) {
      if (container_atlas && container_atlas->full) // for this frame, then there is room again
      {
        static font_glyph_t blank;
        blank.advance_x = font_size * 0.5f;
        return &blank;
      }
      if (c != '?') {
        load('?');
        index = pages[0]['?'] | 0x8000;
        return &glyphs[(index & 0x7FFF) - 1];
      }
      glyph.advance_x = font_size * 0.5f; // no font at all
    }
    glyphs.push_back(glyph);
    index = (std::uint16_t)glyphs.size;
    return &glyphs.back();
  }

  const font_glyph_t* font_t::find_glyph_no_fallback(code_t c) {
    if (c >= 0x20000) { return NULL; }
    const font_glyph_t* glyph = find_glyph(c);
    return !only && pages[c >> 8] && (pages[c >> 8][c & 255] & 0x8000) ? NULL : glyph;
  }

  static inline const char* calc_word_wrap_next_line_start_a(const char* text, const char* text_end) {
    while (text < text_end && char_is_blank_a(*text)) { text++; }
    if (*text == '\n') { text++; }
    return text;
  }

  // Simple word-wrapping for English, not full-featured. Please submit failing cases!
  // This will return the next location to wrap from. If no wrapping if necessary, this will fast-forward to e.g. text_end.
  // FIXME: Much possible improvements (don't cut things like "word !", "word!!!" but cut within "word,,,,", more sensible support for punctuations, support for Unicode punctuations, etc.)
  const char* font_t::calc_word_wrap_position_a(float scale, const char* text, const char* text_end, float wrap_width) {
    // For references, possible wrap point marked with ^
    //  "aaa bbb, ccc,ddd. eee   fff. ggg!"
    //      ^    ^    ^   ^   ^__    ^    ^

    // List of hardcoded separators: .,;!?'"

    // Skip extra blanks after a line returns (that includes not counting them in width computation)
    // e.g. "Hello    world" --> "Hello" "World"

    // Cut words that cannot possibly fit within one line.
    // e.g.: "The tropical fish" with ~5 characters worth of width --> "The tr" "opical" "fish"
    float line_width = 0.0f;
    float word_width = 0.0f;
    float blank_width = 0.0f;
    wrap_width /= scale; // We work with unscaled widths to avoid scaling every characters

    const char* word_end = text;
    const char* prev_word_end = NULL;
    bool inside_word = true;

    const char* s = text;
    while (s < text_end) {
      unsigned int c = (unsigned int)*s;
      const char* next_s;
      if (c < 0x80) { next_s = s + 1; }
      else { next_s = s + text_char_from_utf8(&c, s, text_end); }

      if (c < 32) {
        if (c == '\n') {
          line_width = word_width = blank_width = 0.0f;
          inside_word = true;
          s = next_s;
          continue;
        }
        if (c == '\r') {
          s = next_s;
          continue;
        }
      }

      const float char_width = get_char_advance(c);
      if (char_is_blank_w(c)) {
        if (inside_word) {
          line_width += blank_width;
          blank_width = 0.0f;
          word_end = s;
        }
        blank_width += char_width;
        inside_word = false;
      }
      else {
        word_width += char_width;
        if (inside_word) { word_end = next_s; }
        else {
          prev_word_end = word_end;
          line_width += word_width + blank_width;
          word_width = blank_width = 0.0f;
        }

        // Allow wrapping after punctuation.
        inside_word = (c != '.' && c != ',' && c != ';' && c != '!' && c != '?' && c != '\"');
      }

      // We ignore blank width at the end of the line (they can be skipped)
      if (line_width + word_width > wrap_width) {
        // Words that cannot possibly fit within an entire line will be cut anywhere.
        if (word_width < wrap_width) { s = prev_word_end ? prev_word_end : word_end; }
        break;
      }

      s = next_s;
    }

    // Wrap_width is too small to fit anything. Force displaying 1 character to minimize the height discontinuity.
    // +1 may not be a character start point in UTF-8 but it's ok because caller loops use (text >= word_wrap_eol).
    if (s == text && text < text_end) { return s + 1; }
    return s;
  }

  fan::vec2 font_t::calc_text_size_a(
    float size, float max_width, float wrap_width, const char* text_begin, const char* text_end, const char** remaining) {
    if (!text_end) {
      text_end = text_begin + strlen(text_begin); // FIXME-OPT: Need to avoid this.
    }

    const float line_height = size;
    const float scale = size / font_size;

    fan::vec2 text_size = fan::vec2(0, 0);
    float line_width = 0.0f;

    const bool word_wrap_enabled = (wrap_width > 0.0f);
    const char* word_wrap_eol = NULL;

    const char* s = text_begin;
    while (s < text_end) {
      if (word_wrap_enabled) {
        // Calculate how far we can render. Requires two passes on the string data but keeps the code simple and not intrusive for what's essentially an uncommon feature.
        if (!word_wrap_eol) { word_wrap_eol = calc_word_wrap_position_a(scale, s, text_end, wrap_width - line_width); }

        if (s >= word_wrap_eol) {
          if (text_size.x < line_width) { text_size.x = line_width; }
          text_size.y += line_height;
          line_width = 0.0f;
          word_wrap_eol = NULL;
          s = calc_word_wrap_next_line_start_a(s, text_end); // Wrapping skips upcoming blanks
          continue;
        }
      }

      // Decode and advance source
      const char* prev_s = s;
      unsigned int c = (unsigned int)*s;
      if (c < 0x80) { s += 1; }
      else { s += text_char_from_utf8(&c, s, text_end); }

      if (c < 32) {
        if (c == '\n') {
          text_size.x = max_of(text_size.x, line_width);
          text_size.y += line_height;
          line_width = 0.0f;
          continue;
        }
        if (c == '\r') { continue; }
      }

      const float char_width = get_char_advance(c) * scale;
      if (line_width + char_width >= max_width) {
        s = prev_s;
        break;
      }

      line_width += char_width;
    }

    if (text_size.x < line_width) { text_size.x = line_width; }

    if (line_width > 0 || text_size.y == 0.0f) { text_size.y += line_height; }

    if (remaining) { *remaining = s; }

    return text_size;
  }

  // Note: as with every ImDrawList drawing function, this expects that the font atlas texture is bound.
  void font_t::render_char(draw_list_t* draw_list, float size, const fan::vec2& pos, std::uint32_t col, code_t c) {
    const font_glyph_t* glyph = find_glyph(c);
    if (!glyph || !glyph->visible) { return; }
    if (glyph->colored) { col |= ~col32_a_mask; }
    float scale = (size >= 0.0f) ? (size / font_size) : 1.0f;
    float x = trunc_(pos.x);
    float y = trunc_(pos.y);
    draw_list->add_image_shape(fan::vec2(x + glyph->x0 * scale, y + glyph->y0 * scale),
      fan::vec2(x + glyph->x1 * scale, y + glyph->y1 * scale), fan::vec4(glyph->u0, glyph->v0, glyph->u1, glyph->v1), col,
      draw_shape_letter | (glyph->colored ? draw_shape_colored : 0));
  }

  // Note: as with every ImDrawList drawing function, this expects that the font atlas texture is bound.
  void font_t::render_text(draw_list_t* draw_list, float size, const fan::vec2& pos, std::uint32_t col,
    const fan::vec4& clip_rect, const char* text_begin, const char* text_end, float wrap_width, bool cpu_fine_clip) {
    if (!text_end) {
      text_end =
        text_begin +
        strlen(
          text_begin); // ImGui:: functions generally already provides a valid text_end, so this is merely to handle direct calls.
    }

    // Align to be pixel perfect
    float x = trunc_(pos.x);
    float y = trunc_(pos.y);
    if (y > clip_rect.w) { return; }

    const float scale = size / font_size;
    const float line_height = font_size * scale;
    const float origin_x = x;
    const bool word_wrap_enabled = (wrap_width > 0.0f);

    // Fast-forward to first visible line
    const char* s = text_begin;
    if (y + line_height < clip_rect.y) {
      while (y + line_height < clip_rect.y && s < text_end) {
        const char* line_end = (const char*)memchr(s, '\n', text_end - s);
        if (word_wrap_enabled) {
          // FIXME-OPT: This is not optimal as do first do a search for \n before calling CalcWordWrapPositionA().
          // If the specs for CalcWordWrapPositionA() were reworked to optionally return on \n we could combine both.
          // However it is still better than nothing performing the fast-forward!
          s = calc_word_wrap_position_a(scale, s, line_end ? line_end : text_end, wrap_width);
          s = calc_word_wrap_next_line_start_a(s, text_end);
        }
        else { s = line_end ? line_end + 1 : text_end; }
        y += line_height;
      }
    }

    // For large text, scan for the last visible line in order to avoid over-reserving in the call to PrimReserve()
    // Note that very large horizontal line will still be affected by the issue (e.g. a one megabyte string buffer without a newline will likely crash atm)
    if (text_end - s > 10000 && !word_wrap_enabled) {
      const char* s_end = s;
      float y_end = y;
      while (y_end < clip_rect.w && s_end < text_end) {
        s_end = (const char*)memchr(s_end, '\n', text_end - s_end);
        s_end = s_end ? s_end + 1 : text_end;
        y_end += line_height;
      }
      text_end = s_end;
    }
    if (s == text_end) { return; }

    const std::uint32_t letter = draw_shape_letter | draw_list->_LetterFlags;

    const std::uint32_t col_untinted = col | ~col32_a_mask;
    const char* word_wrap_eol = NULL;

    while (s < text_end) {
      if (word_wrap_enabled) {
        // Calculate how far we can render. Requires two passes on the string data but keeps the code simple and not intrusive for what's essentially an uncommon feature.
        if (!word_wrap_eol) { word_wrap_eol = calc_word_wrap_position_a(scale, s, text_end, wrap_width - (x - origin_x)); }

        if (s >= word_wrap_eol) {
          x = origin_x;
          y += line_height;
          if (y > clip_rect.w) {
            break; // break out of main loop
          }
          word_wrap_eol = NULL;
          s = calc_word_wrap_next_line_start_a(s, text_end); // Wrapping skips upcoming blanks
          continue;
        }
      }

      // Decode and advance source
      unsigned int c = (unsigned int)*s;
      if (c < 0x80) { s += 1; }
      else { s += text_char_from_utf8(&c, s, text_end); }

      if (c < 32) {
        if (c == '\n') {
          x = origin_x;
          y += line_height;
          if (y > clip_rect.w) {
            break; // break out of main loop
          }
          continue;
        }
        if (c == '\r') { continue; }
      }

      const font_glyph_t* glyph = find_glyph((code_t)c);
      if (glyph == NULL) { continue; }

      float char_width = glyph->advance_x * scale;
      if (glyph->visible) {
        // We don't do a second finer clipping test on the Y axis as we've already skipped anything before clip_rect.y and exit once we pass clip_rect.w
        float x1 = x + glyph->x0 * scale;
        float x2 = x + glyph->x1 * scale;
        float y1 = y + glyph->y0 * scale;
        float y2 = y + glyph->y1 * scale;
        if (x1 <= clip_rect.z && x2 >= clip_rect.x) {
          // Render a character
          float u1 = glyph->u0;
          float v1 = glyph->v0;
          float u2 = glyph->u1;
          float v2 = glyph->v1;

          // CPU side clipping used to fit text in their frame when the frame is too small. Only does clipping for axis aligned quads.
          if (cpu_fine_clip) {
            if (x1 < clip_rect.x) {
              u1 = u1 + (1.0f - (x2 - clip_rect.x) / (x2 - x1)) * (u2 - u1);
              x1 = clip_rect.x;
            }
            if (y1 < clip_rect.y) {
              v1 = v1 + (1.0f - (y2 - clip_rect.y) / (y2 - y1)) * (v2 - v1);
              y1 = clip_rect.y;
            }
            if (x2 > clip_rect.z) {
              u2 = u1 + ((clip_rect.z - x1) / (x2 - x1)) * (u2 - u1);
              x2 = clip_rect.z;
            }
            if (y2 > clip_rect.w) {
              v2 = v1 + ((clip_rect.w - y1) / (y2 - y1)) * (v2 - v1);
              y2 = clip_rect.w;
            }
            if (y1 >= y2) {
              x += char_width;
              continue;
            }
          }

          // Support for untinted glyphs
          std::uint32_t glyph_col = glyph->colored ? col_untinted : col;

          draw_list->add_image_shape(fan::vec2(x1, y1), fan::vec2(x2, y2), fan::vec4(u1, v1, u2, v2), glyph_col,
            glyph->colored ? letter | draw_shape_colored : letter);
        }
      }
      x += char_width;
    }
  }

  //------------------------------------------------------- style

  static void dark_colors(fan::color* colors) {
    colors[col_text] = fan::color(1.00f, 1.00f, 1.00f, 1.00f);
    colors[col_text_disabled] = fan::color(0.50f, 0.50f, 0.50f, 1.00f);
    colors[col_window_bg] = fan::color(0.06f, 0.06f, 0.06f, 0.94f);
    colors[col_child_bg] = fan::color(0.00f, 0.00f, 0.00f, 0.00f);
    colors[col_popup_bg] = fan::color(0.08f, 0.08f, 0.08f, 0.94f);
    colors[col_border] = fan::color(0.43f, 0.43f, 0.50f, 0.50f);
    colors[col_border_shadow] = fan::color(0.00f, 0.00f, 0.00f, 0.00f);
    colors[col_frame_bg] = fan::color(0.16f, 0.29f, 0.48f, 0.54f);
    colors[col_frame_bg_hovered] = fan::color(0.26f, 0.59f, 0.98f, 0.40f);
    colors[col_frame_bg_active] = fan::color(0.26f, 0.59f, 0.98f, 0.67f);
    colors[col_title_bg] = fan::color(0.04f, 0.04f, 0.04f, 1.00f);
    colors[col_title_bg_active] = fan::color(0.16f, 0.29f, 0.48f, 1.00f);
    colors[col_title_bg_collapsed] = fan::color(0.00f, 0.00f, 0.00f, 0.51f);
    colors[col_menu_bar_bg] = fan::color(0.14f, 0.14f, 0.14f, 1.00f);
    colors[col_scrollbar_bg] = fan::color(0.02f, 0.02f, 0.02f, 0.53f);
    colors[col_scrollbar_grab] = fan::color(0.31f, 0.31f, 0.31f, 1.00f);
    colors[col_scrollbar_grab_hovered] = fan::color(0.41f, 0.41f, 0.41f, 1.00f);
    colors[col_scrollbar_grab_active] = fan::color(0.51f, 0.51f, 0.51f, 1.00f);
    colors[col_check_mark] = fan::color(0.26f, 0.59f, 0.98f, 1.00f);
    colors[col_slider_grab] = fan::color(0.24f, 0.52f, 0.88f, 1.00f);
    colors[col_slider_grab_active] = fan::color(0.26f, 0.59f, 0.98f, 1.00f);
    colors[col_button] = fan::color(0.26f, 0.59f, 0.98f, 0.40f);
    colors[col_button_hovered] = fan::color(0.26f, 0.59f, 0.98f, 1.00f);
    colors[col_button_active] = fan::color(0.06f, 0.53f, 0.98f, 1.00f);
    colors[col_header] = fan::color(0.26f, 0.59f, 0.98f, 0.31f);
    colors[col_header_hovered] = fan::color(0.26f, 0.59f, 0.98f, 0.80f);
    colors[col_header_active] = fan::color(0.26f, 0.59f, 0.98f, 1.00f);
    colors[col_separator] = colors[col_border];
    colors[col_separator_hovered] = fan::color(0.10f, 0.40f, 0.75f, 0.78f);
    colors[col_separator_active] = fan::color(0.10f, 0.40f, 0.75f, 1.00f);
    colors[col_resize_grip] = fan::color(0.26f, 0.59f, 0.98f, 0.20f);
    colors[col_resize_grip_hovered] = fan::color(0.26f, 0.59f, 0.98f, 0.67f);
    colors[col_resize_grip_active] = fan::color(0.26f, 0.59f, 0.98f, 0.95f);
    colors[col_tab_hovered] = colors[col_header_hovered];
    colors[col_tab] = lerp_of(colors[col_header], colors[col_title_bg_active], 0.80f);
    colors[col_tab_selected] = lerp_of(colors[col_header_active], colors[col_title_bg_active], 0.60f);
    colors[col_tab_selected_overline] = colors[col_header_active];
    colors[col_tab_dimmed] = lerp_of(colors[col_tab], colors[col_title_bg], 0.80f);
    colors[col_tab_dimmed_selected] = lerp_of(colors[col_tab_selected], colors[col_title_bg], 0.40f);
    colors[col_tab_dimmed_selected_overline] = fan::color(0.50f, 0.50f, 0.50f, 0.00f);
    colors[col_docking_preview] = colors[col_header_active];
    colors[col_docking_preview].a *= 0.7f;
    colors[col_docking_empty_bg] = fan::color(0.20f, 0.20f, 0.20f, 1.00f);
    colors[col_plot_lines] = fan::color(0.61f, 0.61f, 0.61f, 1.00f);
    colors[col_plot_lines_hovered] = fan::color(1.00f, 0.43f, 0.35f, 1.00f);
    colors[col_plot_histogram] = fan::color(0.90f, 0.70f, 0.00f, 1.00f);
    colors[col_plot_histogram_hovered] = fan::color(1.00f, 0.60f, 0.00f, 1.00f);
    colors[col_table_header_bg] = fan::color(0.19f, 0.19f, 0.20f, 1.00f);
    colors[col_table_border_strong] = fan::color(0.31f, 0.31f, 0.35f, 1.00f); // Prefer using Alpha=1.0 here
    colors[col_table_border_light] = fan::color(0.23f, 0.23f, 0.25f, 1.00f); // Prefer using Alpha=1.0 here
    colors[col_table_row_bg] = fan::color(0.00f, 0.00f, 0.00f, 0.00f);
    colors[col_table_row_bg_alt] = fan::color(1.00f, 1.00f, 1.00f, 0.06f);
    colors[col_text_link] = colors[col_header_active];
    colors[col_text_selected_bg] = fan::color(0.26f, 0.59f, 0.98f, 0.35f);
    colors[col_drag_drop_target] = fan::color(1.00f, 1.00f, 0.00f, 0.90f);
    colors[col_nav_cursor] = fan::color(0.26f, 0.59f, 0.98f, 1.00f);
    colors[col_nav_windowing_highlight] = fan::color(1.00f, 1.00f, 1.00f, 0.70f);
    colors[col_nav_windowing_dim_bg] = fan::color(0.80f, 0.80f, 0.80f, 0.20f);
    colors[col_modal_window_dim_bg] = fan::color(0.80f, 0.80f, 0.80f, 0.35f);
  }

  style_t::style_t() { dark_colors(Colors); }

  //------------------------------------------------------- small drawings

  static std::uint32_t alpha_blend_colors(std::uint32_t a, std::uint32_t b) {
    const float t = ((b >> col32_a_shift) & 0xFF) / 255.0f;
    return col32(lerp_of((int)(a & 0xFF), (int)(b & 0xFF), t), lerp_of((int)(a >> 8 & 0xFF), (int)(b >> 8 & 0xFF), t),
      lerp_of((int)(a >> 16 & 0xFF), (int)(b >> 16 & 0xFF), t), 0xFF);
  }

  void render_arrow(draw_list_t* draw_list, fan::vec2 pos, std::uint32_t col, dir_t dir, float scale) {
    const float h = draw_list->_Data->font_size * 1.00f;
    float r = h * 0.40f * scale;
    fan::vec2 center = pos + fan::vec2(h * 0.50f, h * 0.50f * scale);

    fan::vec2 a{}, b{}, c{};
    switch (dir) {
      case dir_up:
      case dir_down:
        if (dir == dir_up) { r = -r; }
        a = fan::vec2(+0.000f, +0.750f) * r;
        b = fan::vec2(-0.866f, -0.750f) * r;
        c = fan::vec2(+0.866f, -0.750f) * r;
        break;
      case dir_left:
      case dir_right:
        if (dir == dir_left) { r = -r; }
        a = fan::vec2(+0.750f, +0.000f) * r;
        b = fan::vec2(-0.750f, +0.866f) * r;
        c = fan::vec2(-0.750f, -0.866f) * r;
        break;
      case dir_none:
      case dir_count: break;
    }
    draw_list->add_triangle_filled(center + a, center + b, center + c, col);
  }

  void render_bullet(draw_list_t* draw_list, fan::vec2 pos, std::uint32_t col) {
    // FIXME-OPT: This should be baked in font.
    draw_list->add_circle_filled(pos, draw_list->_Data->font_size * 0.20f, col, 8);
  }

  void render_check_mark(draw_list_t* draw_list, fan::vec2 pos, std::uint32_t col, float sz) {
    float thickness = max_of(sz / 5.0f, 1.0f);
    sz -= thickness * 0.5f;
    pos += fan::vec2(thickness * 0.25f, thickness * 0.25f);

    float third = sz / 3.0f;
    float bx = pos.x + third;
    float by = pos.y + sz - third * 0.5f;
    draw_list->path_line_to(fan::vec2(bx - third, by - third));
    draw_list->path_line_to(fan::vec2(bx, by));
    draw_list->path_line_to(fan::vec2(bx + third * 2.0f, by - third * 2.0f));
    draw_list->path_stroke(col, 0, thickness);
  }

  void render_color_rect_with_alpha_checkerboard(draw_list_t* draw_list, fan::vec2 p_min, fan::vec2 p_max, std::uint32_t col,
    float grid_step, fan::vec2 grid_off, float rounding, draw_flags_t flags) {
    if ((flags & draw_flags_round_corners_mask) == 0) { flags = draw_flags_round_corners_default_e; }
    if (((col & col32_a_mask) >> col32_a_shift) < 0xFF) {
      std::uint32_t col_bg1 = get_color_u32(alpha_blend_colors(col32(204, 204, 204, 255), col));
      std::uint32_t col_bg2 = get_color_u32(alpha_blend_colors(col32(128, 128, 128, 255), col));
      draw_list->add_rect_filled(p_min, p_max, col_bg1, rounding, flags);

      int yi = 0;
      for (float y = p_min.y + grid_off.y; y < p_max.y; y += grid_step, yi++) {
        float y1 = clamp_of(y, p_min.y, p_max.y), y2 = min_of(y + grid_step, p_max.y);
        if (y2 <= y1) { continue; }
        for (float x = p_min.x + grid_off.x + (yi & 1) * grid_step; x < p_max.x; x += grid_step * 2.0f) {
          float x1 = clamp_of(x, p_min.x, p_max.x), x2 = min_of(x + grid_step, p_max.x);
          if (x2 <= x1) { continue; }
          draw_flags_t cell_flags = draw_flags_round_corners_none;
          if (y1 <= p_min.y) {
            if (x1 <= p_min.x) { cell_flags |= draw_flags_round_corners_top_left; }
            if (x2 >= p_max.x) { cell_flags |= draw_flags_round_corners_top_right; }
          }
          if (y2 >= p_max.y) {
            if (x1 <= p_min.x) { cell_flags |= draw_flags_round_corners_bottom_left; }
            if (x2 >= p_max.x) { cell_flags |= draw_flags_round_corners_bottom_right; }
          }

          // Combine flags
          cell_flags = (flags == draw_flags_round_corners_none || cell_flags == draw_flags_round_corners_none)
                         ? draw_flags_round_corners_none
                         : (cell_flags & flags);
          draw_list->add_rect_filled(fan::vec2(x1, y1), fan::vec2(x2, y2), col_bg2, rounding, cell_flags);
        }
      }
    }
    else { draw_list->add_rect_filled(p_min, p_max, col, rounding, flags); }
  }
}
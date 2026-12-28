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

ImDrawListSharedData::ImDrawListSharedData() { memset((void*)this, 0, sizeof(*this)); }
void ImDrawListSharedData::SetCircleTessellationMaxError(float max_error) { CircleSegmentMaxError = max_error; }

//------------------------------------------------------- commands

static bool same_header(const ImDrawCmd& cmd, const ImVec4& clip, ImTextureID texture)
{
    return cmd.TextureId == texture && memcmp(&cmd.ClipRect, &clip, sizeof(clip)) == 0;
}
static bool is_empty(const ImDrawCmd& cmd) { return cmd.ElemCount == 0 && cmd.UserCallback == NULL; }

void ImDrawList::_ResetForNewFrame()
{
    if (_Splitter._Count > 1)
        _Splitter.Merge(this);
    CmdBuffer.resize(0);
    Shapes.resize(0);
    Flags = _Data->InitialFlags;
    memset((void*)&_CmdHeader, 0, sizeof(_CmdHeader));
    _ClipRectStack.resize(0);
    _TextureIdStack.resize(0);
    _Path.resize(0);
    _LetterFlags = 0;
    _Splitter.Clear();
    CmdBuffer.push_back(ImDrawCmd());
}

void ImDrawList::_ClearFreeMemory()
{
    CmdBuffer.clear();
    Shapes.clear();
    Flags = ImDrawListFlags_None;
    _ClipRectStack.clear();
    _TextureIdStack.clear();
    _Path.clear();
    _Splitter.ClearFreeMemory();
}

void ImDrawList::AddDrawCmd()
{
    ImDrawCmd cmd;
    cmd.ClipRect = _CmdHeader.ClipRect;
    cmd.TextureId = _CmdHeader.TextureId;
    cmd.FirstShape = Shapes.Size;
    CmdBuffer.push_back(cmd);
}

void ImDrawList::_PopUnusedDrawCmd()
{
    while (CmdBuffer.Size > 0 && is_empty(CmdBuffer.back()))
        CmdBuffer.pop_back();
}

void ImDrawList::AddCallback(ImDrawCallback callback, void* userdata)
{
    if (!is_empty(CmdBuffer.back()))
        AddDrawCmd();
    CmdBuffer.back().UserCallback = callback;
    CmdBuffer.back().UserCallbackData = userdata;
    AddDrawCmd();
}

void ImDrawList::_TryMergeDrawCmds()
{
    if (CmdBuffer.Size < 2)
        return;
    ImDrawCmd& now = CmdBuffer.back();
    ImDrawCmd& before = CmdBuffer[CmdBuffer.Size - 2];
    if (same_header(now, before.ClipRect, before.TextureId) && before.FirstShape + before.ElemCount == now.FirstShape && !now.UserCallback && !before.UserCallback)
    {
        before.ElemCount += now.ElemCount;
        CmdBuffer.pop_back();
    }
}

void ImDrawList::_OnChangedHeader()
{
    ImDrawCmd& now = CmdBuffer.back();
    if (!is_empty(now))
    {
        if (now.UserCallback || !same_header(now, _CmdHeader.ClipRect, _CmdHeader.TextureId))
            AddDrawCmd();
        return;
    }
    now.ClipRect = _CmdHeader.ClipRect;
    now.TextureId = _CmdHeader.TextureId;
    _TryMergeDrawCmds();
}

void ImDrawList::PushClipRect(const ImVec2& cr_min, const ImVec2& cr_max, bool intersect_with_current_clip_rect)
{
    ImVec4 cr(cr_min.x, cr_min.y, cr_max.x, cr_max.y);
    if (intersect_with_current_clip_rect)
    {
        const ImVec4& now = _CmdHeader.ClipRect;
        cr = ImVec4(ImMax(cr.x, now.x), ImMax(cr.y, now.y), ImMin(cr.z, now.z), ImMin(cr.w, now.w));
    }
    cr.z = ImMax(cr.x, cr.z);
    cr.w = ImMax(cr.y, cr.w);
    _ClipRectStack.push_back(cr);
    _CmdHeader.ClipRect = cr;
    _OnChangedHeader();
}

void ImDrawList::PushClipRectFullScreen()
{
    PushClipRect(ImVec2(_Data->ClipRectFullscreen.x, _Data->ClipRectFullscreen.y), ImVec2(_Data->ClipRectFullscreen.z, _Data->ClipRectFullscreen.w));
}

void ImDrawList::PopClipRect()
{
    _ClipRectStack.pop_back();
    _CmdHeader.ClipRect = _ClipRectStack.Size == 0 ? _Data->ClipRectFullscreen : _ClipRectStack.back();
    _OnChangedHeader();
}

void ImDrawList::PushTextureID(ImTextureID texture_id)
{
    _TextureIdStack.push_back(texture_id);
    _CmdHeader.TextureId = texture_id;
    _OnChangedHeader();
}

void ImDrawList::_SetTextureID(ImTextureID texture_id)
{
    _CmdHeader.TextureId = texture_id;
    _OnChangedHeader();
}

void ImDrawList::PopTextureID()
{
    _TextureIdStack.pop_back();
    _CmdHeader.TextureId = _TextureIdStack.Size == 0 ? (ImTextureID)0 : _TextureIdStack.back();
    _OnChangedHeader();
}

//------------------------------------------------------- lines

// half the angle's normal at a corner, as long as the line's side needs it. Very sharp corners are cut off
static ImVec2 corner_normal(const ImVec2& a, const ImVec2& b)
{
    ImVec2 middle((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
    float length = middle.x * middle.x + middle.y * middle.y;
    if (length < 0.000001f)
        return middle;
    float times = ImMin(1.0f / length, 100.0f);
    return ImVec2(middle.x * times, middle.y * times);
}

static ImVec2 edge_normal(const ImVec2& from, const ImVec2& to)
{
    ImVec2 d(to.x - from.x, to.y - from.y);
    float length = d.x * d.x + d.y * d.y;
    if (length <= 0.0f)
        return ImVec2(0, 0);
    float times = ImRsqrt(length);
    return ImVec2(d.y * times, -d.x * times);
}

void ImDrawList::AddPolyline(const ImVec2* points, const int count, ImU32 col, ImDrawFlags flags, float thickness)
{
    if (count < 2 || (col & IM_COL32_A_MASK) == 0)
        return;
    const bool closed = (flags & ImDrawFlags_Closed) != 0;
    const int pieces = closed ? count : count - 1;
    const float half = ImMax(thickness, 1.0f) * 0.5f, side = half + 0.5f;

    _Data->TempBuffer.reserve(pieces + 1);
    ImVec2* normals = _Data->TempBuffer.Data;
    ImVec2 last(0, 0);
    for (int i = 0; i < pieces; i++)
    {
        ImVec2 n = edge_normal(points[i], points[i + 1 == count ? 0 : i + 1]);
        last = normals[i] = n.x == 0.0f && n.y == 0.0f ? last : n;   // the same point twice
    }
    Shapes.reserve(Shapes.Size + pieces > Shapes.Capacity ? Shapes._grow_capacity(Shapes.Size + pieces) : 0);
    ImVec2 from = closed ? corner_normal(normals[pieces - 1], normals[0]) : normals[0];
    for (int i = 0; i < pieces; i++)
    {
        const ImVec2& a = points[i];
        const ImVec2& b = points[i + 1 == count ? 0 : i + 1];
        ImVec2 to = i + 1 < pieces ? corner_normal(normals[i], normals[i + 1]) : closed ? corner_normal(normals[i], normals[0]) : normals[i];
        ImDrawShape* s = AddShape(ImDrawShape_Line, col);
        s->p[0] = ImVec2(a.x - from.x * side, a.y - from.y * side);
        s->p[1] = ImVec2(a.x + from.x * side, a.y + from.y * side);
        s->p[2] = ImVec2(b.x - to.x * side, b.y - to.y * side);
        s->p[3] = ImVec2(b.x + to.x * side, b.y + to.y * side);
        s->uv = ImVec4(side, half, 0, 0);
        s->col2 = col;
        from = to;
    }
}

void ImDrawList::AddLine(const ImVec2& p1, const ImVec2& p2, ImU32 col, float thickness)
{
    const ImVec2 points[] = { ImVec2(p1.x + 0.5f, p1.y + 0.5f), ImVec2(p2.x + 0.5f, p2.y + 0.5f) };
    AddPolyline(points, 2, col, 0, thickness);
}

//------------------------------------------------------- filled polygons

void ImDrawList::AddTriangleFilledMultiColor(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col1, ImU32 col2, ImU32 col3)
{
    ImDrawShape* s = AddShape(ImDrawShape_Triangle, col1);
    s->p[0] = p1; s->p[1] = p2; s->p[2] = p3;
    s->col2 = col2; s->col3 = col3;
}

static float turn(const ImVec2& a, const ImVec2& b, const ImVec2& c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

// the inside a half pixel in, around it an edge that fades out
void ImDrawList::_FillPoly(const ImVec2* points, int count, ImU32 col, bool concave)
{
    if (count < 3 || (col & IM_COL32_A_MASK) == 0)
        return;
    const ImU32 none = col & ~IM_COL32_A_MASK;
    _Data->TempBuffer.reserve(count * 3);
    ImVec2 *normals = _Data->TempBuffer.Data, *inner = normals + count, *outer = inner + count;
    float around = 0.0f;
    for (int i = 0; i < count; i++)
    {
        const ImVec2 &a = points[i], &b = points[i + 1 == count ? 0 : i + 1];
        around += a.x * b.y - b.x * a.y;
        normals[i] = edge_normal(a, b);
    }
    const float half = concave && around < 0.0f ? -0.5f : 0.5f;
    for (int i = 0; i < count; i++)
    {
        ImVec2 n = corner_normal(normals[i == 0 ? count - 1 : i - 1], normals[i]);
        inner[i] = ImVec2(points[i].x - n.x * half, points[i].y - n.y * half);
        outer[i] = ImVec2(points[i].x + n.x * half, points[i].y + n.y * half);
    }
    for (int i = 0; i < count; i++)
    {
        int next = i + 1 == count ? 0 : i + 1;
        AddTriangleFilledMultiColor(inner[i], outer[i], outer[next], col, none, none);
        AddTriangleFilledMultiColor(inner[i], outer[next], inner[next], col, none, col);
    }
    if (!concave)
    {
        for (int i = 2; i < count; i++)
            AddTriangleFilledMultiColor(inner[0], inner[i - 1], inner[i], col, col, col);
        return;
    }
    // corners that nothing else is in are cut off one by one
    ImVector<int> left;
    left.resize(count);
    for (int i = 0; i < count; i++)
        left[i] = i;
    for (int i = 0, tried = 0; left.Size > 3 && tried <= left.Size; )
    {
        int n = left.Size;
        i %= n;
        const ImVec2 &a = inner[left[(i + n - 1) % n]], &b = inner[left[i]], &c = inner[left[(i + 1) % n]];
        bool ear = turn(a, b, c) * half > 0.0f;
        for (int k = 2; ear && k < n - 1; k++)
        {
            const ImVec2& p = inner[left[(i + k) % n]];
            ear = !(turn(a, b, p) * half >= 0.0f && turn(b, c, p) * half >= 0.0f && turn(c, a, p) * half >= 0.0f);
        }
        if (ear)
        {
            AddTriangleFilledMultiColor(a, b, c, col, col, col);
            left.erase(left.Data + i);
            tried = 0;
        }
        else
        {
            i++;
            tried++;
        }
    }
    if (left.Size == 3)
        AddTriangleFilledMultiColor(inner[left[0]], inner[left[1]], inner[left[2]], col, col, col);
}
void ImDrawList::AddConvexPolyFilled(const ImVec2* points, const int count, ImU32 col) { _FillPoly(points, count, col, false); }
void ImDrawList::AddConcavePolyFilled(const ImVec2* points, const int count, ImU32 col) { _FillPoly(points, count, col, true); }

//------------------------------------------------------- paths

int ImDrawList::_CalcCircleAutoSegmentCount(float radius) const
{
    float error = _Data->CircleSegmentMaxError > 0.0f ? _Data->CircleSegmentMaxError : 0.3f;
    int count = (int)ImCeil(IM_PI / ImAcos(1.0f - ImMin(error, radius) / ImMax(radius, 0.01f)));
    return ImClamp((count + 1) / 2 * 2, 4, 512);
}

void ImDrawList::PathEllipticalArcTo(const ImVec2& center, const ImVec2& radius, float rot, float a_min, float a_max, int num_segments)
{
    if (num_segments <= 0)
        num_segments = ImMax((int)ImCeil(_CalcCircleAutoSegmentCount(ImMax(radius.x, radius.y)) * ImFabs(a_max - a_min) / (IM_PI * 2.0f)), 1);
    const float c = ImCos(rot), s = ImSin(rot);
    _Path.reserve(_Path.Size + num_segments + 1);
    for (int i = 0; i <= num_segments; i++)
    {
        const float a = a_min + (a_max - a_min) * i / num_segments;
        const float x = ImCos(a) * radius.x, y = ImSin(a) * radius.y;
        _Path.push_back(ImVec2(center.x + x * c - y * s, center.y + x * s + y * c));
    }
}
void ImDrawList::PathArcTo(const ImVec2& center, float radius, float a_min, float a_max, int num_segments)
{
    if (radius < 0.5f)
        _Path.push_back(center);
    else
        PathEllipticalArcTo(center, ImVec2(radius, radius), 0.0f, a_min, a_max, num_segments);
}
void ImDrawList::PathArcToFast(const ImVec2& center, float radius, int a_min_of_12, int a_max_of_12)
{
    PathArcTo(center, radius, a_min_of_12 * IM_PI / 6.0f, a_max_of_12 * IM_PI / 6.0f);
}

ImVec2 ImBezierCubicCalc(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, float t)
{
    const float u = 1.0f - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
    return ImVec2(a * p1.x + b * p2.x + c * p3.x + d * p4.x, a * p1.y + b * p2.y + c * p3.y + d * p4.y);
}
ImVec2 ImBezierQuadraticCalc(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, float t)
{
    const float u = 1.0f - t, a = u * u, b = 2 * u * t, c = t * t;
    return ImVec2(a * p1.x + b * p2.x + c * p3.x, a * p1.y + b * p2.y + c * p3.y);
}

static float distance(const ImVec2& a, const ImVec2& b) { return ImSqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)); }

void ImDrawList::PathBezierCubicCurveTo(const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, int num_segments)
{
    const ImVec2 p1 = _Path.back();
    if (num_segments <= 0)
        num_segments = ImClamp((int)(ImSqrt(distance(p1, p2) + distance(p2, p3) + distance(p3, p4)) * 1.5f), 8, 96);
    for (int i = 1; i <= num_segments; i++)
        _Path.push_back(ImBezierCubicCalc(p1, p2, p3, p4, (float)i / num_segments));
}
void ImDrawList::PathBezierQuadraticCurveTo(const ImVec2& p2, const ImVec2& p3, int num_segments)
{
    const ImVec2 p1 = _Path.back();
    if (num_segments <= 0)
        num_segments = ImClamp((int)(ImSqrt(distance(p1, p2) + distance(p2, p3)) * 1.5f), 8, 96);
    for (int i = 1; i <= num_segments; i++)
        _Path.push_back(ImBezierQuadraticCalc(p1, p2, p3, (float)i / num_segments));
}
void ImDrawList::AddBezierCubic(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, ImU32 col, float thickness, int num_segments)
{
    PathLineTo(p1);
    PathBezierCubicCurveTo(p2, p3, p4, num_segments);
    PathStroke(col, 0, thickness);
}
void ImDrawList::AddBezierQuadratic(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col, float thickness, int num_segments)
{
    PathLineTo(p1);
    PathBezierQuadraticCurveTo(p2, p3, num_segments);
    PathStroke(col, 0, thickness);
}

//------------------------------------------------------- boxes and circles

// which corners as four bits, and the radius they can have in this box
static ImU32 round_corners(const ImVec2& a, const ImVec2& b, ImDrawFlags flags, float* rounding)
{
    if ((flags & ImDrawFlags_RoundCornersMask_) == 0)
        flags |= ImDrawFlags_RoundCornersAll;
    const ImU32 corners = (flags >> 4) & 15;
    const bool across = (corners & 3) == 3 || (corners & 12) == 12, down = (corners & 5) == 5 || (corners & 10) == 10;
    *rounding = ImMin(*rounding, ImMin(ImFabs(b.x - a.x) * (across ? 0.5f : 1.0f), ImFabs(b.y - a.y) * (down ? 0.5f : 1.0f)));
    return *rounding < 0.5f ? 0 : corners;
}

void ImDrawList::PathRect(const ImVec2& a, const ImVec2& b, float rounding, ImDrawFlags flags)
{
    const ImU32 corners = round_corners(a, b, flags, &rounding);
    const float tl = corners & 1 ? rounding : 0, tr = corners & 2 ? rounding : 0, bl = corners & 4 ? rounding : 0, br = corners & 8 ? rounding : 0;
    PathArcToFast(ImVec2(a.x + tl, a.y + tl), tl, 6, 9);
    PathArcToFast(ImVec2(b.x - tr, a.y + tr), tr, 9, 12);
    PathArcToFast(ImVec2(b.x - br, b.y - br), br, 0, 3);
    PathArcToFast(ImVec2(a.x + bl, b.y - bl), bl, 3, 6);
}

void ImDrawList::AddRect(const ImVec2& p_min, const ImVec2& p_max, ImU32 col, float rounding, ImDrawFlags flags, float thickness)
{
    if ((col & IM_COL32_A_MASK) == 0)
        return;
    ImDrawShape* s = AddShape(ImDrawShape_RoundBox, col);
    s->p[0] = ImVec2(p_min.x + 0.5f, p_min.y + 0.5f);   // the middle of the line
    s->p[1] = ImVec2(p_max.x - 0.5f, p_max.y - 0.5f);
    s->kind |= round_corners(s->p[0], s->p[1], flags, &rounding) << ImDrawShape_Corners;
    s->p[2] = ImVec2(rounding, ImMax(thickness, 1.0f));
}

void ImDrawList::AddRectFilled(const ImVec2& p_min, const ImVec2& p_max, ImU32 col, float rounding, ImDrawFlags flags)
{
    if ((col & IM_COL32_A_MASK) == 0)
        return;
    const ImU32 corners = rounding < 0.5f ? 0 : round_corners(p_min, p_max, flags, &rounding);
    ImDrawShape* s = AddShape(corners ? ImDrawShape_RoundBox | corners << ImDrawShape_Corners : ImDrawShape_Box, col);
    s->p[0] = p_min;
    s->p[1] = p_max;
    s->p[2] = ImVec2(rounding, 0.0f);
}

void ImDrawList::AddRectFilledMultiColor(const ImVec2& a, const ImVec2& c, ImU32 upr_left, ImU32 upr_right, ImU32 bot_right, ImU32 bot_left)
{
    if (((upr_left | upr_right | bot_right | bot_left) & IM_COL32_A_MASK) == 0)
        return;
    AddTriangleFilledMultiColor(a, ImVec2(c.x, a.y), c, upr_left, upr_right, bot_right);
    AddTriangleFilledMultiColor(a, c, ImVec2(a.x, c.y), upr_left, bot_right, bot_left);
}

void ImDrawList::AddCircle(const ImVec2& center, float radius, ImU32 col, int num_segments, float thickness)
{
    if (radius < 0.5f)
        return;
    if (num_segments > 0 && num_segments < 12)
        return AddNgon(center, radius, col, num_segments, thickness);
    AddRect(ImVec2(center.x - radius, center.y - radius), ImVec2(center.x + radius, center.y + radius), col, radius, 0, thickness);
}
void ImDrawList::AddCircleFilled(const ImVec2& center, float radius, ImU32 col, int num_segments)
{
    if (radius < 0.5f)
        return;
    if (num_segments > 0 && num_segments < 12)
        return AddNgonFilled(center, radius, col, num_segments);
    AddRectFilled(ImVec2(center.x - radius, center.y - radius), ImVec2(center.x + radius, center.y + radius), col, radius);
}
void ImDrawList::AddSoftSpot(const ImVec2& center, const ImVec2& radius, ImU32 col)
{
    ImDrawShape* s = AddShape(ImDrawShape_SoftSpot, col);
    s->p[0] = ImVec2(center.x - radius.x, center.y - radius.y);
    s->p[1] = ImVec2(center.x + radius.x, center.y + radius.y);
    s->p[2] = ImVec2(0.0f, 0.0f);
}
void ImDrawList::AddNgon(const ImVec2& center, float radius, ImU32 col, int num_segments, float thickness)
{
    if (num_segments <= 2)
        return;
    PathArcTo(center, radius - 0.5f, 0.0f, IM_PI * 2.0f * (num_segments - 1) / num_segments, num_segments - 1);
    PathStroke(col, ImDrawFlags_Closed, thickness);
}
void ImDrawList::AddNgonFilled(const ImVec2& center, float radius, ImU32 col, int num_segments)
{
    if (num_segments <= 2)
        return;
    PathArcTo(center, radius, 0.0f, IM_PI * 2.0f * (num_segments - 1) / num_segments, num_segments - 1);
    PathFillConvex(col);
}
void ImDrawList::AddEllipse(const ImVec2& center, const ImVec2& radius, ImU32 col, float rot, int num_segments, float thickness)
{
    if (num_segments <= 0)
        num_segments = _CalcCircleAutoSegmentCount(ImMax(radius.x, radius.y));
    PathEllipticalArcTo(center, radius, rot, 0.0f, IM_PI * 2.0f * (num_segments - 1) / num_segments, num_segments - 1);
    PathStroke(col, ImDrawFlags_Closed, thickness);
}
void ImDrawList::AddEllipseFilled(const ImVec2& center, const ImVec2& radius, ImU32 col, float rot, int num_segments)
{
    if (num_segments <= 0)
        num_segments = _CalcCircleAutoSegmentCount(ImMax(radius.x, radius.y));
    PathEllipticalArcTo(center, radius, rot, 0.0f, IM_PI * 2.0f * (num_segments - 1) / num_segments, num_segments - 1);
    PathFillConvex(col);
}
void ImDrawList::AddQuad(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, ImU32 col, float thickness)
{
    const ImVec2 points[] = { p1, p2, p3, p4 };
    AddPolyline(points, 4, col, ImDrawFlags_Closed, thickness);
}
void ImDrawList::AddQuadFilled(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, ImU32 col)
{
    const ImVec2 points[] = { p1, p2, p3, p4 };
    AddConvexPolyFilled(points, 4, col);
}
void ImDrawList::AddTriangle(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col, float thickness)
{
    const ImVec2 points[] = { p1, p2, p3 };
    AddPolyline(points, 3, col, ImDrawFlags_Closed, thickness);
}
void ImDrawList::AddTriangleFilled(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col)
{
    const ImVec2 points[] = { p1, p2, p3 };
    AddConvexPolyFilled(points, 3, col);
}

//------------------------------------------------------- pictures

void ImDrawList::AddImage(ImTextureID texture, const ImVec2& p_min, const ImVec2& p_max, const ImVec2& uv_min, const ImVec2& uv_max, ImU32 col)
{
    if ((col & IM_COL32_A_MASK) == 0)
        return;
    const bool other = texture != _CmdHeader.TextureId;
    if (other)
        PushTextureID(texture);
    AddImageShape(p_min, p_max, ImVec4(uv_min.x, uv_min.y, uv_max.x, uv_max.y), col);
    if (other)
        PopTextureID();
}

void ImDrawList::AddImageQuad(ImTextureID texture, const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, const ImVec2& uv1, const ImVec2& uv2, const ImVec2& uv3, const ImVec2& uv4, ImU32 col)
{
    if ((col & IM_COL32_A_MASK) == 0)
        return;
    const bool other = texture != _CmdHeader.TextureId;
    if (other)
        PushTextureID(texture);
    for (int i = 0; i < 2; i++)
    {
        ImDrawShape* s = AddShape(ImDrawShape_Triangle | ImDrawShape_Textured, col);
        s->col2 = s->col3 = col;
        s->p[0] = p1; s->p[1] = i ? p3 : p2; s->p[2] = i ? p4 : p3;
        const ImVec2 &b = i ? uv3 : uv2, &c = i ? uv4 : uv3;
        s->p[3] = uv1;
        s->uv = ImVec4(b.x, b.y, c.x, c.y);
    }
    if (other)
        PopTextureID();
}

void ImDrawList::AddImageRounded(ImTextureID texture, const ImVec2& p_min, const ImVec2& p_max, const ImVec2& uv_min, const ImVec2& uv_max, ImU32 col, float rounding, ImDrawFlags flags)
{
    if ((col & IM_COL32_A_MASK) == 0)
        return;
    const ImU32 corners = rounding < 0.5f ? 0 : round_corners(p_min, p_max, flags, &rounding);
    if (corners == 0)
        return AddImage(texture, p_min, p_max, uv_min, uv_max, col);
    const bool other = texture != _CmdHeader.TextureId;
    if (other)
        PushTextureID(texture);
    ImDrawShape* s = AddShape(ImDrawShape_RoundImage | ImDrawShape_Textured | corners << ImDrawShape_Corners, col);
    s->p[0] = p_min;
    s->p[1] = p_max;
    s->p[2] = ImVec2(rounding, 0.0f);
    s->uv = ImVec4(uv_min.x, uv_min.y, uv_max.x, uv_max.y);
    if (other)
        PopTextureID();
}

//------------------------------------------------------- shapes changed afterwards

static ImU32 fade(ImU32 col, float alpha)
{
    return (col & ~IM_COL32_A_MASK) | ((ImU32)((col >> IM_COL32_A_SHIFT) * alpha) << IM_COL32_A_SHIFT);
}

void ImDrawList::FadeShapes(int first, float alpha)
{
    for (int i = first; i < Shapes.Size; i++)
    {
        ImDrawShape& s = Shapes.Data[i];
        s.col = fade(s.col, alpha);
        s.col2 = fade(s.col2, alpha);
        s.col3 = fade(s.col3, alpha);
    }
}

void ImDrawList::RotateShapes(int first, const ImVec2& pivot_in, float cos_a, float sin_a, const ImVec2& pivot_out)
{
    for (int i = first; i < Shapes.Size; i++)
    {
        ImDrawShape& s = Shapes.Data[i];
        const int points = (s.kind & ImDrawShape_KindMask) == ImDrawShape_Triangle ? 3 : 4;
        for (int k = 0; k < points; k++)
        {
            const float x = s.p[k].x - pivot_in.x, y = s.p[k].y - pivot_in.y;
            s.p[k] = ImVec2(x * cos_a - y * sin_a + pivot_out.x, x * sin_a + y * cos_a + pivot_out.y);
        }
    }
}

//------------------------------------------------------- layers

void ImDrawListSplitter::ClearFreeMemory()
{
    for (int i = 0; i < _Channels.Size; i++)
    {
        if (i == _Current)
            memset((void*)&_Channels[i], 0, sizeof(_Channels[i]));   // the list itself has these
        _Channels[i]._CmdBuffer.clear();
        _Channels[i]._Shapes.clear();
    }
    _Current = 0;
    _Count = 1;
    _Channels.clear();
}

void ImDrawListSplitter::Split(ImDrawList*, int channels_count)
{
    const int before = _Channels.Size;
    if (before < channels_count)
    {
        _Channels.reserve(channels_count);
        _Channels.resize(channels_count);
        memset((void*)(_Channels.Data + before), 0, sizeof(ImDrawChannel) * (channels_count - before));
    }
    _Count = channels_count;
    memset((void*)&_Channels[0], 0, sizeof(ImDrawChannel));
    for (int i = 1; i < channels_count; i++)
    {
        _Channels[i]._CmdBuffer.resize(0);
        _Channels[i]._Shapes.resize(0);
    }
}

static void check_last_command(ImDrawList* list)
{
    if (list->CmdBuffer.Size == 0 || list->CmdBuffer.back().UserCallback)
        return list->AddDrawCmd();
    ImDrawCmd& last = list->CmdBuffer.back();
    if (last.ElemCount == 0)
    {
        last.ClipRect = list->_CmdHeader.ClipRect;
        last.TextureId = list->_CmdHeader.TextureId;
    }
    else if (!same_header(last, list->_CmdHeader.ClipRect, list->_CmdHeader.TextureId))
        list->AddDrawCmd();
}

void ImDrawListSplitter::Merge(ImDrawList* list)
{
    if (_Count <= 1)
        return;
    SetCurrentChannel(list, 0);
    list->_PopUnusedDrawCmd();
    int commands = list->CmdBuffer.Size, shapes = list->Shapes.Size;
    for (int i = 1; i < _Count; i++)
    {
        commands += _Channels[i]._CmdBuffer.Size;
        shapes += _Channels[i]._Shapes.Size;
    }
    list->CmdBuffer.reserve(commands + 1);
    list->Shapes.reserve(shapes);
    for (int i = 1; i < _Count; i++)
    {
        ImDrawChannel& ch = _Channels[i];
        const int offset = list->Shapes.Size;
        for (ImDrawCmd cmd : ch._CmdBuffer)
        {
            if (is_empty(cmd))
                continue;
            cmd.FirstShape += offset;
            list->CmdBuffer.push_back(cmd);
            list->_TryMergeDrawCmds();
        }
        if (ch._Shapes.Size > 0)
        {
            memcpy((void*)(list->Shapes.Data + offset), ch._Shapes.Data, ch._Shapes.size_in_bytes());
            list->Shapes.Size += ch._Shapes.Size;
        }
    }
    check_last_command(list);
    _Count = 1;
}

void ImDrawListSplitter::SetCurrentChannel(ImDrawList* list, int idx)
{
    if (_Current == idx)
        return;
    memcpy((void*)&_Channels[_Current]._CmdBuffer, &list->CmdBuffer, sizeof(list->CmdBuffer));
    memcpy((void*)&_Channels[_Current]._Shapes, &list->Shapes, sizeof(list->Shapes));
    _Current = idx;
    memcpy((void*)&list->CmdBuffer, &_Channels[idx]._CmdBuffer, sizeof(list->CmdBuffer));
    memcpy((void*)&list->Shapes, &_Channels[idx]._Shapes, sizeof(list->Shapes));
    check_last_command(list);
}

//------------------------------------------------------- the whole frame

void ImDrawData::Clear()
{
    Valid = false;
    CmdListsCount = TotalShapes = 0;
    CmdLists.resize(0);
    DisplayPos = DisplaySize = FramebufferScale = ImVec2(0.0f, 0.0f);
    OwnerViewport = NULL;
}

void ImGui::AddDrawListToDrawDataEx(ImDrawData* draw_data, ImVector<ImDrawList*>* out_list, ImDrawList* draw_list)
{
    if (draw_list->CmdBuffer.Size == 0 || (draw_list->CmdBuffer.Size == 1 && is_empty(draw_list->CmdBuffer[0])))
        return;
    out_list->push_back(draw_list);
    draw_data->CmdListsCount++;
    draw_data->TotalShapes += draw_list->Shapes.Size;
}

void ImDrawData::AddDrawList(ImDrawList* draw_list)
{
    draw_list->_PopUnusedDrawCmd();
    ImGui::AddDrawListToDrawDataEx(this, &CmdLists, draw_list);
}

//------------------------------------------------------- text

static float GTextOutlineThickness = 0.0f;
static ImU32 GTextOutlineColor = IM_COL32(0, 0, 0, 255);
// fan: the atlas has subpixel glyphs (the backend draws them per colour): an outline's vertices get u + 2, which the
// backend's subpixel shader takes as "grey coverage", so the outline has no colour fringes
static bool GTextSubpixel = false;
void ImGui::SetTextSubpixel(bool enabled) { GTextSubpixel = enabled; }
// fan: a shadow (one soft copy down right) instead of the ring around the letters
static bool GTextOutlineShadow = false;
void ImGui::SetTextOutlineShadow(bool shadow) { GTextOutlineShadow = shadow; }
// fan: no outline while above 0: text on a solid field (a button, a slider, a tab) reads without one, and a dark ring
// that small filled the letters in
static int GTextOutlineOff = 0;
void ImGui::PushTextOutlineOff() { GTextOutlineOff++; }
void ImGui::PopTextOutlineOff() { GTextOutlineOff--; }

void ImGui::SetTextOutline(float thickness, ImU32 color)
{
    GTextOutlineThickness = thickness;
    GTextOutlineColor = color;
}

void ImDrawList::AddText(ImFont* font, float font_size, const ImVec2& pos, ImU32 col, const char* text_begin, const char* text_end, float wrap_width, const ImVec4* cpu_fine_clip_rect)
{
    if ((col & IM_COL32_A_MASK) == 0)
        return;

    // Accept null ranges
    if (text_begin == text_end || text_begin[0] == 0)
        return;
    if (text_end == NULL)
        text_end = text_begin + strlen(text_begin);

    // Pull default font/size from the shared ImDrawListSharedData instance
    if (font == NULL)
        font = _Data->Font;
    if (font_size == 0.0f)
        font_size = _Data->FontSize;

    ImVec4 clip_rect = _CmdHeader.ClipRect;
    if (cpu_fine_clip_rect)
    {
        clip_rect.x = ImMax(clip_rect.x, cpu_fine_clip_rect->x);
        clip_rect.y = ImMax(clip_rect.y, cpu_fine_clip_rect->y);
        clip_rect.z = ImMin(clip_rect.z, cpu_fine_clip_rect->z);
        clip_rect.w = ImMin(clip_rect.w, cpu_fine_clip_rect->w);
    }
    // fan: the outline first, the text over it. Light text only: a dark one (on a light field) needs none
    if (GTextOutlineThickness > 0.0f && GTextOutlineOff == 0)
    {
        float r = ((col >> IM_COL32_R_SHIFT) & 0xFF) / 255.0f, g = ((col >> IM_COL32_G_SHIFT) & 0xFF) / 255.0f, b = ((col >> IM_COL32_B_SHIFT) & 0xFF) / 255.0f;
        if (r * 0.3f + g * 0.59f + b * 0.11f > 0.35f)
        {
            unsigned int text_alpha = (col >> IM_COL32_A_SHIFT) & 0xFF;
            unsigned int outline_alpha = ((GTextOutlineColor >> IM_COL32_A_SHIFT) & 0xFF) * text_alpha / 255;
            ImU32 outline = (GTextOutlineColor & ~IM_COL32_A_MASK) | (outline_alpha << IM_COL32_A_SHIFT);
            // whole pixels: RenderText truncates the position, 0.7 to one side and -0.7 to the other made a lopsided
            // outline. Soft: the sides at about half strength, the diagonals lighter still to round the corners. A
            // full ring that dark filled small letters in
            const float t = ImMax(1.0f, IM_ROUND(GTextOutlineThickness));
            auto with_alpha = [&](unsigned int a) { return (GTextOutlineColor & ~IM_COL32_A_MASK) | (a << IM_COL32_A_SHIFT); };
            _LetterFlags = ImDrawShape_Grey;
            if (outline_alpha > 0 && GTextOutlineShadow)
            {
                // a shadow: one copy a pixel down and right, a fainter one past it
                font->RenderText(this, font_size, ImVec2(pos.x + t, pos.y + t), with_alpha(outline_alpha * 3 / 4), clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
                font->RenderText(this, font_size, ImVec2(pos.x + t + 1.0f, pos.y + t + 1.0f), with_alpha(outline_alpha / 4), clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
            }
            else if (outline_alpha > 0)
            {
                ImU32 side = with_alpha(outline_alpha * 11 / 20), diagonal = with_alpha(outline_alpha * 3 / 10);
                const ImVec2 offsets[8] = { ImVec2(-t, 0), ImVec2(t, 0), ImVec2(0, -t), ImVec2(0, t), ImVec2(-t, -t), ImVec2(t, -t), ImVec2(-t, t), ImVec2(t, t) };
                for (int i = 0; i < 8; i++)
                    font->RenderText(this, font_size, ImVec2(pos.x + offsets[i].x, pos.y + offsets[i].y), i < 4 ? side : diagonal, clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
            }
            _LetterFlags = 0;
        }
    }
    font->RenderText(this, font_size, pos, col, clip_rect, text_begin, text_end, wrap_width, cpu_fine_clip_rect != NULL);
}

void ImDrawList::AddText(const ImVec2& pos, ImU32 col, const char* text_begin, const char* text_end)
{
    AddText(NULL, 0.0f, pos, col, text_begin, text_end);
}


ImU32* ImFontAtlas::Place(int width, int height, int* x, int* y)
{
    if (width > Width || Full)
        return NULL;
    // the lowest row it fits in without wasting a third of it
    Row* row = NULL;
    for (Row& r : Rows)
        if (r.Height >= height && r.Height <= height + height / 3 + 2 && r.X + width <= Width && (!row || r.Height < row->Height))
            row = &r;
    if (!row)
    {
        const int top = Rows.Size ? Rows.back().Y + Rows.back().Height : 0;
        int tall = ImMax(Height, 512);
        while (tall < top + height)
            tall *= 2;
        if (tall > MaxHeight)
        {
            Full = true;
            return NULL;
        }
        if (tall != Height)
        {
            ImU32* larger = (ImU32*)IM_ALLOC((size_t)tall * Width * 4);
            memset(larger, 0, (size_t)tall * Width * 4);
            if (Pixels)
                memcpy(larger, Pixels, (size_t)Height * Width * 4);
            IM_FREE(Pixels);
            Pixels = larger;
            Height = tall;
        }
        Row added = { top, height, 0 };
        Rows.push_back(added);
        row = &Rows.back();
    }
    *x = row->X;
    *y = row->Y;
    row->X += width;
    if (DirtyMaxX <= DirtyMinX)
    {
        DirtyMinX = Width;
        DirtyMinY = MaxHeight;
        DirtyMaxX = DirtyMaxY = 0;
    }
    DirtyMinX = ImMin(DirtyMinX, *x);
    DirtyMinY = ImMin(DirtyMinY, *y);
    DirtyMaxX = ImMax(DirtyMaxX, *x + width);
    DirtyMaxY = ImMax(DirtyMaxY, *y + height);
    return Pixels + (size_t)*y * Width + *x;
}

void ImFontAtlas::ForgetLetters()
{
    for (ImFont* font : Fonts)
        font->Forget();
    Rows.resize(0);
    if (Pixels)
        memset(Pixels, 0, (size_t)Height * Width * 4);
    DirtyMinX = DirtyMinY = 0;
    DirtyMaxX = Width;
    DirtyMaxY = Height;
    Full = false;
    Generation++;
}

void ImFont::Forget()
{
    for (ImU16*& page : Pages)
    {
        if (page)
            IM_FREE(page);
        page = NULL;
    }
    Glyphs.resize(0);
}

// 0x8000 is set for a character no font has: it is drawn as ?
const ImFontGlyph* ImFont::Load(ImWchar c)
{
    if (c >= 0x20000)
        c = '?';
    if (!Pages[c >> 8])
    {
        Pages[c >> 8] = (ImU16*)IM_ALLOC(256 * sizeof(ImU16));
        memset(Pages[c >> 8], 0, 256 * sizeof(ImU16));
    }
    ImU16& index = Pages[c >> 8][c & 255];
    if (index)
        return &Glyphs[(index & 0x7FFF) - 1];

    ImFontGlyph glyph;
    memset(&glyph, 0, sizeof(glyph));
    glyph.Codepoint = c;
    if (c == '\t')
        glyph.AdvanceX = GetCharAdvance(' ') * 4.0f;
    else if (c >= 32 && !(ContainerAtlas && ContainerAtlas->LoadGlyph && ContainerAtlas->LoadGlyph(this, c, &glyph)))
    {
        if (ContainerAtlas && ContainerAtlas->Full)   // for this frame, then there is room again
        {
            static ImFontGlyph blank;
            blank.AdvanceX = FontSize * 0.5f;
            return &blank;
        }
        if (c != '?')
        {
            Load('?');
            index = Pages[0]['?'] | 0x8000;
            return &Glyphs[(index & 0x7FFF) - 1];
        }
        glyph.AdvanceX = FontSize * 0.5f;        // no font at all
    }
    Glyphs.push_back(glyph);
    index = (ImU16)Glyphs.Size;
    return &Glyphs.back();
}

const ImFontGlyph* ImFont::FindGlyphNoFallback(ImWchar c)
{
    if (c >= 0x20000)
        return NULL;
    const ImFontGlyph* glyph = FindGlyph(c);
    return !Only && Pages[c >> 8] && (Pages[c >> 8][c & 255] & 0x8000) ? NULL : glyph;
}

static inline const char* CalcWordWrapNextLineStartA(const char* text, const char* text_end)
{
    while (text < text_end && ImCharIsBlankA(*text))
        text++;
    if (*text == '\n')
        text++;
    return text;
}

// Simple word-wrapping for English, not full-featured. Please submit failing cases!
// This will return the next location to wrap from. If no wrapping if necessary, this will fast-forward to e.g. text_end.
// FIXME: Much possible improvements (don't cut things like "word !", "word!!!" but cut within "word,,,,", more sensible support for punctuations, support for Unicode punctuations, etc.)
const char* ImFont::CalcWordWrapPositionA(float scale, const char* text, const char* text_end, float wrap_width)
{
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
    while (s < text_end)
    {
        unsigned int c = (unsigned int)*s;
        const char* next_s;
        if (c < 0x80)
            next_s = s + 1;
        else
            next_s = s + ImTextCharFromUtf8(&c, s, text_end);

        if (c < 32)
        {
            if (c == '\n')
            {
                line_width = word_width = blank_width = 0.0f;
                inside_word = true;
                s = next_s;
                continue;
            }
            if (c == '\r')
            {
                s = next_s;
                continue;
            }
        }

        const float char_width = GetCharAdvance(c);
        if (ImCharIsBlankW(c))
        {
            if (inside_word)
            {
                line_width += blank_width;
                blank_width = 0.0f;
                word_end = s;
            }
            blank_width += char_width;
            inside_word = false;
        }
        else
        {
            word_width += char_width;
            if (inside_word)
            {
                word_end = next_s;
            }
            else
            {
                prev_word_end = word_end;
                line_width += word_width + blank_width;
                word_width = blank_width = 0.0f;
            }

            // Allow wrapping after punctuation.
            inside_word = (c != '.' && c != ',' && c != ';' && c != '!' && c != '?' && c != '\"');
        }

        // We ignore blank width at the end of the line (they can be skipped)
        if (line_width + word_width > wrap_width)
        {
            // Words that cannot possibly fit within an entire line will be cut anywhere.
            if (word_width < wrap_width)
                s = prev_word_end ? prev_word_end : word_end;
            break;
        }

        s = next_s;
    }

    // Wrap_width is too small to fit anything. Force displaying 1 character to minimize the height discontinuity.
    // +1 may not be a character start point in UTF-8 but it's ok because caller loops use (text >= word_wrap_eol).
    if (s == text && text < text_end)
        return s + 1;
    return s;
}

ImVec2 ImFont::CalcTextSizeA(float size, float max_width, float wrap_width, const char* text_begin, const char* text_end, const char** remaining)
{
    if (!text_end)
        text_end = text_begin + strlen(text_begin); // FIXME-OPT: Need to avoid this.

    const float line_height = size;
    const float scale = size / FontSize;

    ImVec2 text_size = ImVec2(0, 0);
    float line_width = 0.0f;

    const bool word_wrap_enabled = (wrap_width > 0.0f);
    const char* word_wrap_eol = NULL;

    const char* s = text_begin;
    while (s < text_end)
    {
        if (word_wrap_enabled)
        {
            // Calculate how far we can render. Requires two passes on the string data but keeps the code simple and not intrusive for what's essentially an uncommon feature.
            if (!word_wrap_eol)
                word_wrap_eol = CalcWordWrapPositionA(scale, s, text_end, wrap_width - line_width);

            if (s >= word_wrap_eol)
            {
                if (text_size.x < line_width)
                    text_size.x = line_width;
                text_size.y += line_height;
                line_width = 0.0f;
                word_wrap_eol = NULL;
                s = CalcWordWrapNextLineStartA(s, text_end); // Wrapping skips upcoming blanks
                continue;
            }
        }

        // Decode and advance source
        const char* prev_s = s;
        unsigned int c = (unsigned int)*s;
        if (c < 0x80)
            s += 1;
        else
            s += ImTextCharFromUtf8(&c, s, text_end);

        if (c < 32)
        {
            if (c == '\n')
            {
                text_size.x = ImMax(text_size.x, line_width);
                text_size.y += line_height;
                line_width = 0.0f;
                continue;
            }
            if (c == '\r')
                continue;
        }

        const float char_width = GetCharAdvance(c) * scale;
        if (line_width + char_width >= max_width)
        {
            s = prev_s;
            break;
        }

        line_width += char_width;
    }

    if (text_size.x < line_width)
        text_size.x = line_width;

    if (line_width > 0 || text_size.y == 0.0f)
        text_size.y += line_height;

    if (remaining)
        *remaining = s;

    return text_size;
}

// Note: as with every ImDrawList drawing function, this expects that the font atlas texture is bound.
void ImFont::RenderChar(ImDrawList* draw_list, float size, const ImVec2& pos, ImU32 col, ImWchar c)
{
    const ImFontGlyph* glyph = FindGlyph(c);
    if (!glyph || !glyph->Visible)
        return;
    if (glyph->Colored)
        col |= ~IM_COL32_A_MASK;
    float scale = (size >= 0.0f) ? (size / FontSize) : 1.0f;
    float x = IM_TRUNC(pos.x);
    float y = IM_TRUNC(pos.y);
    draw_list->AddImageShape(ImVec2(x + glyph->X0 * scale, y + glyph->Y0 * scale), ImVec2(x + glyph->X1 * scale, y + glyph->Y1 * scale), ImVec4(glyph->U0, glyph->V0, glyph->U1, glyph->V1), col, ImDrawShape_Letter | (glyph->Colored ? ImDrawShape_Colored : 0));
}

// Note: as with every ImDrawList drawing function, this expects that the font atlas texture is bound.
void ImFont::RenderText(ImDrawList* draw_list, float size, const ImVec2& pos, ImU32 col, const ImVec4& clip_rect, const char* text_begin, const char* text_end, float wrap_width, bool cpu_fine_clip)
{
    if (!text_end)
        text_end = text_begin + strlen(text_begin); // ImGui:: functions generally already provides a valid text_end, so this is merely to handle direct calls.

    // Align to be pixel perfect
    float x = IM_TRUNC(pos.x);
    float y = IM_TRUNC(pos.y);
    if (y > clip_rect.w)
        return;

    const float scale = size / FontSize;
    const float line_height = FontSize * scale;
    const float origin_x = x;
    const bool word_wrap_enabled = (wrap_width > 0.0f);

    // Fast-forward to first visible line
    const char* s = text_begin;
    if (y + line_height < clip_rect.y)
        while (y + line_height < clip_rect.y && s < text_end)
        {
            const char* line_end = (const char*)memchr(s, '\n', text_end - s);
            if (word_wrap_enabled)
            {
                // FIXME-OPT: This is not optimal as do first do a search for \n before calling CalcWordWrapPositionA().
                // If the specs for CalcWordWrapPositionA() were reworked to optionally return on \n we could combine both.
                // However it is still better than nothing performing the fast-forward!
                s = CalcWordWrapPositionA(scale, s, line_end ? line_end : text_end, wrap_width);
                s = CalcWordWrapNextLineStartA(s, text_end);
            }
            else
            {
                s = line_end ? line_end + 1 : text_end;
            }
            y += line_height;
        }

    // For large text, scan for the last visible line in order to avoid over-reserving in the call to PrimReserve()
    // Note that very large horizontal line will still be affected by the issue (e.g. a one megabyte string buffer without a newline will likely crash atm)
    if (text_end - s > 10000 && !word_wrap_enabled)
    {
        const char* s_end = s;
        float y_end = y;
        while (y_end < clip_rect.w && s_end < text_end)
        {
            s_end = (const char*)memchr(s_end, '\n', text_end - s_end);
            s_end = s_end ? s_end + 1 : text_end;
            y_end += line_height;
        }
        text_end = s_end;
    }
    if (s == text_end)
        return;

    const ImU32 letter = ImDrawShape_Letter | draw_list->_LetterFlags;

    const ImU32 col_untinted = col | ~IM_COL32_A_MASK;
    const char* word_wrap_eol = NULL;

    while (s < text_end)
    {
        if (word_wrap_enabled)
        {
            // Calculate how far we can render. Requires two passes on the string data but keeps the code simple and not intrusive for what's essentially an uncommon feature.
            if (!word_wrap_eol)
                word_wrap_eol = CalcWordWrapPositionA(scale, s, text_end, wrap_width - (x - origin_x));

            if (s >= word_wrap_eol)
            {
                x = origin_x;
                y += line_height;
                if (y > clip_rect.w)
                    break; // break out of main loop
                word_wrap_eol = NULL;
                s = CalcWordWrapNextLineStartA(s, text_end); // Wrapping skips upcoming blanks
                continue;
            }
        }

        // Decode and advance source
        unsigned int c = (unsigned int)*s;
        if (c < 0x80)
            s += 1;
        else
            s += ImTextCharFromUtf8(&c, s, text_end);

        if (c < 32)
        {
            if (c == '\n')
            {
                x = origin_x;
                y += line_height;
                if (y > clip_rect.w)
                    break; // break out of main loop
                continue;
            }
            if (c == '\r')
                continue;
        }

        const ImFontGlyph* glyph = FindGlyph((ImWchar)c);
        if (glyph == NULL)
            continue;

        float char_width = glyph->AdvanceX * scale;
        if (glyph->Visible)
        {
            // We don't do a second finer clipping test on the Y axis as we've already skipped anything before clip_rect.y and exit once we pass clip_rect.w
            float x1 = x + glyph->X0 * scale;
            float x2 = x + glyph->X1 * scale;
            float y1 = y + glyph->Y0 * scale;
            float y2 = y + glyph->Y1 * scale;
            if (x1 <= clip_rect.z && x2 >= clip_rect.x)
            {
                // Render a character
                float u1 = glyph->U0;
                float v1 = glyph->V0;
                float u2 = glyph->U1;
                float v2 = glyph->V1;

                // CPU side clipping used to fit text in their frame when the frame is too small. Only does clipping for axis aligned quads.
                if (cpu_fine_clip)
                {
                    if (x1 < clip_rect.x)
                    {
                        u1 = u1 + (1.0f - (x2 - clip_rect.x) / (x2 - x1)) * (u2 - u1);
                        x1 = clip_rect.x;
                    }
                    if (y1 < clip_rect.y)
                    {
                        v1 = v1 + (1.0f - (y2 - clip_rect.y) / (y2 - y1)) * (v2 - v1);
                        y1 = clip_rect.y;
                    }
                    if (x2 > clip_rect.z)
                    {
                        u2 = u1 + ((clip_rect.z - x1) / (x2 - x1)) * (u2 - u1);
                        x2 = clip_rect.z;
                    }
                    if (y2 > clip_rect.w)
                    {
                        v2 = v1 + ((clip_rect.w - y1) / (y2 - y1)) * (v2 - v1);
                        y2 = clip_rect.w;
                    }
                    if (y1 >= y2)
                    {
                        x += char_width;
                        continue;
                    }
                }

                // Support for untinted glyphs
                ImU32 glyph_col = glyph->Colored ? col_untinted : col;

                draw_list->AddImageShape(ImVec2(x1, y1), ImVec2(x2, y2), ImVec4(u1, v1, u2, v2), glyph_col, glyph->Colored ? letter | ImDrawShape_Colored : letter);
            }
        }
        x += char_width;
    }
}

//------------------------------------------------------- style

static void dark_colors(ImVec4* colors)
{
    colors[ImGuiCol_Text]                   = ImVec4(1.00f, 1.00f, 1.00f, 1.00f);
    colors[ImGuiCol_TextDisabled]           = ImVec4(0.50f, 0.50f, 0.50f, 1.00f);
    colors[ImGuiCol_WindowBg]               = ImVec4(0.06f, 0.06f, 0.06f, 0.94f);
    colors[ImGuiCol_ChildBg]                = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_PopupBg]                = ImVec4(0.08f, 0.08f, 0.08f, 0.94f);
    colors[ImGuiCol_Border]                 = ImVec4(0.43f, 0.43f, 0.50f, 0.50f);
    colors[ImGuiCol_BorderShadow]           = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_FrameBg]                = ImVec4(0.16f, 0.29f, 0.48f, 0.54f);
    colors[ImGuiCol_FrameBgHovered]         = ImVec4(0.26f, 0.59f, 0.98f, 0.40f);
    colors[ImGuiCol_FrameBgActive]          = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
    colors[ImGuiCol_TitleBg]                = ImVec4(0.04f, 0.04f, 0.04f, 1.00f);
    colors[ImGuiCol_TitleBgActive]          = ImVec4(0.16f, 0.29f, 0.48f, 1.00f);
    colors[ImGuiCol_TitleBgCollapsed]       = ImVec4(0.00f, 0.00f, 0.00f, 0.51f);
    colors[ImGuiCol_MenuBarBg]              = ImVec4(0.14f, 0.14f, 0.14f, 1.00f);
    colors[ImGuiCol_ScrollbarBg]            = ImVec4(0.02f, 0.02f, 0.02f, 0.53f);
    colors[ImGuiCol_ScrollbarGrab]          = ImVec4(0.31f, 0.31f, 0.31f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabHovered]   = ImVec4(0.41f, 0.41f, 0.41f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabActive]    = ImVec4(0.51f, 0.51f, 0.51f, 1.00f);
    colors[ImGuiCol_CheckMark]              = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_SliderGrab]             = ImVec4(0.24f, 0.52f, 0.88f, 1.00f);
    colors[ImGuiCol_SliderGrabActive]       = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_Button]                 = ImVec4(0.26f, 0.59f, 0.98f, 0.40f);
    colors[ImGuiCol_ButtonHovered]          = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_ButtonActive]           = ImVec4(0.06f, 0.53f, 0.98f, 1.00f);
    colors[ImGuiCol_Header]                 = ImVec4(0.26f, 0.59f, 0.98f, 0.31f);
    colors[ImGuiCol_HeaderHovered]          = ImVec4(0.26f, 0.59f, 0.98f, 0.80f);
    colors[ImGuiCol_HeaderActive]           = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_Separator]              = colors[ImGuiCol_Border];
    colors[ImGuiCol_SeparatorHovered]       = ImVec4(0.10f, 0.40f, 0.75f, 0.78f);
    colors[ImGuiCol_SeparatorActive]        = ImVec4(0.10f, 0.40f, 0.75f, 1.00f);
    colors[ImGuiCol_ResizeGrip]             = ImVec4(0.26f, 0.59f, 0.98f, 0.20f);
    colors[ImGuiCol_ResizeGripHovered]      = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
    colors[ImGuiCol_ResizeGripActive]       = ImVec4(0.26f, 0.59f, 0.98f, 0.95f);
    colors[ImGuiCol_TabHovered]             = colors[ImGuiCol_HeaderHovered];
    colors[ImGuiCol_Tab]                    = ImLerp(colors[ImGuiCol_Header],       colors[ImGuiCol_TitleBgActive], 0.80f);
    colors[ImGuiCol_TabSelected]            = ImLerp(colors[ImGuiCol_HeaderActive], colors[ImGuiCol_TitleBgActive], 0.60f);
    colors[ImGuiCol_TabSelectedOverline]    = colors[ImGuiCol_HeaderActive];
    colors[ImGuiCol_TabDimmed]              = ImLerp(colors[ImGuiCol_Tab],          colors[ImGuiCol_TitleBg], 0.80f);
    colors[ImGuiCol_TabDimmedSelected]      = ImLerp(colors[ImGuiCol_TabSelected],  colors[ImGuiCol_TitleBg], 0.40f);
    colors[ImGuiCol_TabDimmedSelectedOverline] = ImVec4(0.50f, 0.50f, 0.50f, 0.00f);
    colors[ImGuiCol_DockingPreview]         = colors[ImGuiCol_HeaderActive] * ImVec4(1.0f, 1.0f, 1.0f, 0.7f);
    colors[ImGuiCol_DockingEmptyBg]         = ImVec4(0.20f, 0.20f, 0.20f, 1.00f);
    colors[ImGuiCol_PlotLines]              = ImVec4(0.61f, 0.61f, 0.61f, 1.00f);
    colors[ImGuiCol_PlotLinesHovered]       = ImVec4(1.00f, 0.43f, 0.35f, 1.00f);
    colors[ImGuiCol_PlotHistogram]          = ImVec4(0.90f, 0.70f, 0.00f, 1.00f);
    colors[ImGuiCol_PlotHistogramHovered]   = ImVec4(1.00f, 0.60f, 0.00f, 1.00f);
    colors[ImGuiCol_TableHeaderBg]          = ImVec4(0.19f, 0.19f, 0.20f, 1.00f);
    colors[ImGuiCol_TableBorderStrong]      = ImVec4(0.31f, 0.31f, 0.35f, 1.00f);   // Prefer using Alpha=1.0 here
    colors[ImGuiCol_TableBorderLight]       = ImVec4(0.23f, 0.23f, 0.25f, 1.00f);   // Prefer using Alpha=1.0 here
    colors[ImGuiCol_TableRowBg]             = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_TableRowBgAlt]          = ImVec4(1.00f, 1.00f, 1.00f, 0.06f);
    colors[ImGuiCol_TextLink]               = colors[ImGuiCol_HeaderActive];
    colors[ImGuiCol_TextSelectedBg]         = ImVec4(0.26f, 0.59f, 0.98f, 0.35f);
    colors[ImGuiCol_DragDropTarget]         = ImVec4(1.00f, 1.00f, 0.00f, 0.90f);
    colors[ImGuiCol_NavCursor]              = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_NavWindowingHighlight]  = ImVec4(1.00f, 1.00f, 1.00f, 0.70f);
    colors[ImGuiCol_NavWindowingDimBg]      = ImVec4(0.80f, 0.80f, 0.80f, 0.20f);
    colors[ImGuiCol_ModalWindowDimBg]       = ImVec4(0.80f, 0.80f, 0.80f, 0.35f);
}

ImGuiStyle::ImGuiStyle() { dark_colors(Colors); }

void ImGuiStyle::ScaleAllSizes(float times)
{
    for (ImVec2* v : { &WindowPadding, &WindowMinSize, &FramePadding, &ItemSpacing, &ItemInnerSpacing, &CellPadding, &TouchExtraPadding,
        &SeparatorTextPadding, &DisplayWindowPadding, &DisplaySafeAreaPadding })
        *v = ImTrunc(*v * times);
    for (float* v : { &WindowRounding, &ChildRounding, &PopupRounding, &FrameRounding, &IndentSpacing, &ColumnsMinSpacing, &ScrollbarSize,
        &ScrollbarRounding, &GrabMinSize, &GrabRounding, &LogSliderDeadzone, &TabRounding, &TabBarOverlineSize, &DockingSeparatorSize, &MouseCursorScale })
        *v = ImTrunc(*v * times);
    if (TabMinWidthForCloseButton != FLT_MAX)
        TabMinWidthForCloseButton = ImTrunc(TabMinWidthForCloseButton * times);
}

//------------------------------------------------------- small drawings

static float ImAcos01(float x) { return x <= 0.0f ? IM_PI * 0.5f : x >= 1.0f ? 0.0f : acosf(x); }

static ImU32 ImAlphaBlendColors(ImU32 a, ImU32 b)
{
    const float t = ((b >> IM_COL32_A_SHIFT) & 0xFF) / 255.0f;
    return IM_COL32(ImLerp((int)(a & 0xFF), (int)(b & 0xFF), t), ImLerp((int)(a >> 8 & 0xFF), (int)(b >> 8 & 0xFF), t), ImLerp((int)(a >> 16 & 0xFF), (int)(b >> 16 & 0xFF), t), 0xFF);
}

void ImGui::RenderArrow(ImDrawList* draw_list, ImVec2 pos, ImU32 col, ImGuiDir dir, float scale)
{
    const float h = draw_list->_Data->FontSize * 1.00f;
    float r = h * 0.40f * scale;
    ImVec2 center = pos + ImVec2(h * 0.50f, h * 0.50f * scale);

    ImVec2 a, b, c;
    switch (dir)
    {
    case ImGuiDir_Up:
    case ImGuiDir_Down:
        if (dir == ImGuiDir_Up) r = -r;
        a = ImVec2(+0.000f, +0.750f) * r;
        b = ImVec2(-0.866f, -0.750f) * r;
        c = ImVec2(+0.866f, -0.750f) * r;
        break;
    case ImGuiDir_Left:
    case ImGuiDir_Right:
        if (dir == ImGuiDir_Left) r = -r;
        a = ImVec2(+0.750f, +0.000f) * r;
        b = ImVec2(-0.750f, +0.866f) * r;
        c = ImVec2(-0.750f, -0.866f) * r;
        break;
    case ImGuiDir_None:
    case ImGuiDir_COUNT:
        break;
    }
    draw_list->AddTriangleFilled(center + a, center + b, center + c, col);
}

void ImGui::RenderBullet(ImDrawList* draw_list, ImVec2 pos, ImU32 col)
{
    // FIXME-OPT: This should be baked in font.
    draw_list->AddCircleFilled(pos, draw_list->_Data->FontSize * 0.20f, col, 8);
}

void ImGui::RenderCheckMark(ImDrawList* draw_list, ImVec2 pos, ImU32 col, float sz)
{
    float thickness = ImMax(sz / 5.0f, 1.0f);
    sz -= thickness * 0.5f;
    pos += ImVec2(thickness * 0.25f, thickness * 0.25f);

    float third = sz / 3.0f;
    float bx = pos.x + third;
    float by = pos.y + sz - third * 0.5f;
    draw_list->PathLineTo(ImVec2(bx - third, by - third));
    draw_list->PathLineTo(ImVec2(bx, by));
    draw_list->PathLineTo(ImVec2(bx + third * 2.0f, by - third * 2.0f));
    draw_list->PathStroke(col, 0, thickness);
}

void ImGui::RenderRectFilledRangeH(ImDrawList* draw_list, const ImRect& rect, ImU32 col, float x_start_norm, float x_end_norm, float rounding)
{
    if (x_end_norm == x_start_norm)
        return;
    if (x_start_norm > x_end_norm)
        ImSwap(x_start_norm, x_end_norm);

    ImVec2 p0 = ImVec2(ImLerp(rect.Min.x, rect.Max.x, x_start_norm), rect.Min.y);
    ImVec2 p1 = ImVec2(ImLerp(rect.Min.x, rect.Max.x, x_end_norm), rect.Max.y);
    if (rounding == 0.0f)
    {
        draw_list->AddRectFilled(p0, p1, col, 0.0f);
        return;
    }

    rounding = ImClamp(ImMin((rect.Max.x - rect.Min.x) * 0.5f, (rect.Max.y - rect.Min.y) * 0.5f) - 1.0f, 0.0f, rounding);
    const float inv_rounding = 1.0f / rounding;
    const float arc0_b = ImAcos01(1.0f - (p0.x - rect.Min.x) * inv_rounding);
    const float arc0_e = ImAcos01(1.0f - (p1.x - rect.Min.x) * inv_rounding);
    const float half_pi = IM_PI * 0.5f; // We will == compare to this because we know this is the exact value ImAcos01 can return.
    const float x0 = ImMax(p0.x, rect.Min.x + rounding);
    if (arc0_b == arc0_e)
    {
        draw_list->PathLineTo(ImVec2(x0, p1.y));
        draw_list->PathLineTo(ImVec2(x0, p0.y));
    }
    else if (arc0_b == 0.0f && arc0_e == half_pi)
    {
        draw_list->PathArcToFast(ImVec2(x0, p1.y - rounding), rounding, 3, 6); // BL
        draw_list->PathArcToFast(ImVec2(x0, p0.y + rounding), rounding, 6, 9); // TR
    }
    else
    {
        draw_list->PathArcTo(ImVec2(x0, p1.y - rounding), rounding, IM_PI - arc0_e, IM_PI - arc0_b); // BL
        draw_list->PathArcTo(ImVec2(x0, p0.y + rounding), rounding, IM_PI + arc0_b, IM_PI + arc0_e); // TR
    }
    if (p1.x > rect.Min.x + rounding)
    {
        const float arc1_b = ImAcos01(1.0f - (rect.Max.x - p1.x) * inv_rounding);
        const float arc1_e = ImAcos01(1.0f - (rect.Max.x - p0.x) * inv_rounding);
        const float x1 = ImMin(p1.x, rect.Max.x - rounding);
        if (arc1_b == arc1_e)
        {
            draw_list->PathLineTo(ImVec2(x1, p0.y));
            draw_list->PathLineTo(ImVec2(x1, p1.y));
        }
        else if (arc1_b == 0.0f && arc1_e == half_pi)
        {
            draw_list->PathArcToFast(ImVec2(x1, p0.y + rounding), rounding, 9, 12); // TR
            draw_list->PathArcToFast(ImVec2(x1, p1.y - rounding), rounding, 0, 3);  // BR
        }
        else
        {
            draw_list->PathArcTo(ImVec2(x1, p0.y + rounding), rounding, -arc1_e, -arc1_b); // TR
            draw_list->PathArcTo(ImVec2(x1, p1.y - rounding), rounding, +arc1_b, +arc1_e); // BR
        }
    }
    draw_list->PathFillConvex(col);
}

void ImGui::RenderColorRectWithAlphaCheckerboard(ImDrawList* draw_list, ImVec2 p_min, ImVec2 p_max, ImU32 col, float grid_step, ImVec2 grid_off, float rounding, ImDrawFlags flags)
{
    if ((flags & ImDrawFlags_RoundCornersMask_) == 0)
        flags = ImDrawFlags_RoundCornersDefault_;
    if (((col & IM_COL32_A_MASK) >> IM_COL32_A_SHIFT) < 0xFF)
    {
        ImU32 col_bg1 = GetColorU32(ImAlphaBlendColors(IM_COL32(204, 204, 204, 255), col));
        ImU32 col_bg2 = GetColorU32(ImAlphaBlendColors(IM_COL32(128, 128, 128, 255), col));
        draw_list->AddRectFilled(p_min, p_max, col_bg1, rounding, flags);

        int yi = 0;
        for (float y = p_min.y + grid_off.y; y < p_max.y; y += grid_step, yi++)
        {
            float y1 = ImClamp(y, p_min.y, p_max.y), y2 = ImMin(y + grid_step, p_max.y);
            if (y2 <= y1)
                continue;
            for (float x = p_min.x + grid_off.x + (yi & 1) * grid_step; x < p_max.x; x += grid_step * 2.0f)
            {
                float x1 = ImClamp(x, p_min.x, p_max.x), x2 = ImMin(x + grid_step, p_max.x);
                if (x2 <= x1)
                    continue;
                ImDrawFlags cell_flags = ImDrawFlags_RoundCornersNone;
                if (y1 <= p_min.y) { if (x1 <= p_min.x) cell_flags |= ImDrawFlags_RoundCornersTopLeft; if (x2 >= p_max.x) cell_flags |= ImDrawFlags_RoundCornersTopRight; }
                if (y2 >= p_max.y) { if (x1 <= p_min.x) cell_flags |= ImDrawFlags_RoundCornersBottomLeft; if (x2 >= p_max.x) cell_flags |= ImDrawFlags_RoundCornersBottomRight; }

                // Combine flags
                cell_flags = (flags == ImDrawFlags_RoundCornersNone || cell_flags == ImDrawFlags_RoundCornersNone) ? ImDrawFlags_RoundCornersNone : (cell_flags & flags);
                draw_list->AddRectFilled(ImVec2(x1, y1), ImVec2(x2, y2), col_bg2, rounding, cell_flags);
            }
        }
    }
    else
    {
        draw_list->AddRectFilled(p_min, p_max, col, rounding, flags);
    }
}


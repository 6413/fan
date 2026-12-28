// The frame, the input, what an item is, where things go in a window, drag and drop, the settings file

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
#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <imm.h>
#endif

module fan.graphics.gui.core;

ImGuiContext* GImGui = NULL;
void (*GTestItemAdd)(ImGuiID id, const ImRect& bb) = NULL;
void (*GTestItemInfo)(ImGuiID id, const char* label) = NULL;

// in gui_windows.cpp
namespace ImGui
{
    void WindowsNewFrame();             // hovered window, moving, the wheel
    void WindowsEndFrame();
    void WindowsRender();
    void NavNewFrame();
    void WindowSettingsStartup();
    void WindowSettingsShutdown();
}
void NavAddItem(ImGuiWindow* window, ImGuiID id, const ImRect& rect, ImGuiItemFlags flags);

//------------------------------------------------------- memory, text, numbers

static ImGuiMemAllocFunc alloc_func = [](size_t size, void*) -> void* { return malloc(size); };
static ImGuiMemFreeFunc  free_func = [](void* p, void*) { free(p); };
static void*             alloc_data = NULL;

void* ImGui::MemAlloc(size_t size) { return alloc_func(size, alloc_data); }
void  ImGui::MemFree(void* p) { if (p) free_func(p, alloc_data); }
void  ImGui::SetAllocatorFunctions(ImGuiMemAllocFunc a, ImGuiMemFreeFunc f, void* user_data) { alloc_func = a; free_func = f; alloc_data = user_data; }

struct CrcTable
{
    ImU32 At[256];
    constexpr CrcTable() : At()
    {
        for (ImU32 i = 0; i < 256; i++)
        {
            ImU32 c = i;
            for (int k = 0; k < 8; k++)
                c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            At[i] = c;
        }
    }
};
static constexpr CrcTable crc_table;

ImGuiID ImHashData(const void* data, size_t size, ImGuiID seed)
{
    ImU32 crc = ~seed;
    for (const unsigned char *p = (const unsigned char*)data, *end = p + size; p < end; p++)
        crc = (crc >> 8) ^ crc_table.At[(crc & 0xFF) ^ *p];
    return ~crc;
}

ImGuiID ImHashStr(const char* text, size_t size, ImGuiID seed)
{
    seed = ~seed;
    ImU32 crc = seed;
    const char* end = size ? text + size : NULL;
    for (const char* p = text; end ? p < end : *p != 0; p++)
    {
        if (p[0] == '#' && (!end || end - p >= 3) && p[1] == '#' && p[2] == '#')
            crc = seed;
        crc = (crc >> 8) ^ crc_table.At[(crc & 0xFF) ^ (unsigned char)*p];
    }
    return ~crc;
}

int ImFormatStringV(char* buf, size_t size, const char* fmt, va_list args)
{
    int n = vsnprintf(buf, size, fmt, args);
    if (buf == NULL)
        return n;
    if (n < 0 || n >= (int)size)
        n = (int)size - 1;
    buf[n] = 0;
    return n;
}
int ImFormatString(char* buf, size_t size, const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    const int n = ImFormatStringV(buf, size, fmt, args);
    va_end(args);
    return n;
}
void ImStrncpy(char* to, const char* from, size_t size)
{
    if (size == 0)
        return;
    const size_t n = ImMin(strlen(from), size - 1);
    memmove(to, from, n);
    to[n] = 0;
}

// what is not a letter comes as one byte of U+FFFD
int ImTextCharFromUtf8(unsigned int* out, const char* text, const char* end)
{
    const unsigned char* s = (const unsigned char*)text;
    const int n = s[0] < 0x80 ? 1 : s[0] < 0xC2 ? 0 : s[0] < 0xE0 ? 2 : s[0] < 0xF0 ? 3 : s[0] < 0xF5 ? 4 : 0;
    if (n == 1)
    {
        *out = s[0];
        return s[0] ? 1 : 0;
    }
    *out = IM_UNICODE_CODEPOINT_INVALID;
    if (n == 0)
        return 1;
    unsigned int c = s[0] & (0xFF >> (n + 1));
    for (int i = 1; i < n; i++)
    {
        if ((end && text + i >= end) || (s[i] & 0xC0) != 0x80)
            return i;
        c = c << 6 | (s[i] & 0x3F);
    }
    if (!(n == 3 && c < 0x800) && !(n == 4 && (c < 0x10000 || c > IM_UNICODE_CODEPOINT_MAX)) && !(c >= 0xD800 && c < 0xE000))
        *out = c;
    return n;
}
int ImTextCountUtf8BytesFromChar(unsigned int c) { return c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : c <= IM_UNICODE_CODEPOINT_MAX ? 4 : 3; }
const char* ImTextCharToUtf8(char out[5], unsigned int c)
{
    const int n = ImTextCountUtf8BytesFromChar(c);
    if (c > IM_UNICODE_CODEPOINT_MAX)
        c = IM_UNICODE_CODEPOINT_INVALID;
    for (int i = n - 1; i > 0; i--, c >>= 6)
        out[i] = (char)(0x80 | (c & 0x3F));
    out[0] = (char)(n == 1 ? c : (0xF00 >> n & 0xFF) | c);
    out[n] = 0;
    return out;
}
const char* ImTextFindPreviousUtf8Codepoint(const char* begin, const char* at)
{
    while (at > begin)
        if ((*--at & 0xC0) != 0x80)
            return at;
    return begin;
}

const char* ImGui::FormatTemp(const char** end, const char* fmt, va_list args)
{
    ImGuiContext& g = *GImGui;
    if (fmt[0] == '%' && fmt[1] == 's' && fmt[2] == 0)      // as it is, however long
    {
        const char* text = va_arg(args, const char*);
        if (text == NULL)
            text = "(null)";
        if (end) *end = text + strlen(text);
        return text;
    }
    va_list again;
    va_copy(again, args);
    if (g.TempBuffer.Size < 1024)
        g.TempBuffer.resize(1024);
    int n = vsnprintf(g.TempBuffer.Data, (size_t)g.TempBuffer.Size, fmt, args);
    if (n >= g.TempBuffer.Size)
    {
        g.TempBuffer.resize(n + 1);
        n = vsnprintf(g.TempBuffer.Data, (size_t)g.TempBuffer.Size, fmt, again);
    }
    va_end(again);
    n = ImMax(n, 0);
    g.TempBuffer.Data[n] = 0;
    if (end) *end = g.TempBuffer.Data + n;
    return g.TempBuffer.Data;
}

void ImGui::AppendF(ImVector<char>* out, const char* fmt, ...)
{
    va_list args, again;
    va_start(args, fmt);
    va_copy(again, args);
    const int n = vsnprintf(NULL, 0, fmt, args), at = out->Size;
    if (n > 0)
    {
        out->resize(at + n + 1);
        vsnprintf(out->Data + at, (size_t)n + 1, fmt, again);
        out->Size--;
    }
    va_end(again);
    va_end(args);
}

ImGuiStorage::Pair* ImGuiStorage::Find(ImGuiID key) const
{
    int a = 0, b = Data.Size;
    while (a < b)
    {
        const int m = (a + b) / 2;
        if (Data.Data[m].Key < key) a = m + 1; else b = m;
    }
    return a < Data.Size && Data.Data[a].Key == key ? Data.Data + a : NULL;
}
ImGuiStorage::Pair* ImGuiStorage::Make(ImGuiID key, bool* added)
{
    int a = 0, b = Data.Size;
    while (a < b)
    {
        const int m = (a + b) / 2;
        if (Data.Data[m].Key < key) a = m + 1; else b = m;
    }
    *added = a == Data.Size || Data.Data[a].Key != key;
    if (*added)
    {
        Pair p;
        p.Key = key;
        p.P = NULL;
        Data.insert(Data.Data + a, p);
    }
    return Data.Data + a;
}

//------------------------------------------------------- input

ImGuiIO::ImGuiIO() { for (int i = 0; i < 5; i++) MouseDownDuration[i] = MouseDownDurationPrev[i] = -1.0f; }

static ImGuiIO::KeyData* key_data(ImGuiKey key)
{
    if (key & ImGuiMod_Mask_)
        key = key == ImGuiMod_Ctrl ? ImGuiKey_ReservedForModCtrl : key == ImGuiMod_Shift ? ImGuiKey_ReservedForModShift : key == ImGuiMod_Alt ? ImGuiKey_ReservedForModAlt : ImGuiKey_ReservedForModSuper;
    return &GImGui->IO.KeysData[key - ImGuiKey_NamedKey_BEGIN];
}
static int      key_index(ImGuiKey key) { return (int)(key_data(key) - GImGui->IO.KeysData); }
static bool     is_named(ImGuiKey key) { return (key & ImGuiMod_Mask_) != 0 || (key >= ImGuiKey_NamedKey_BEGIN && key < ImGuiKey_NamedKey_END); }
static ImGuiKey mouse_key(int button) { return (ImGuiKey)(ImGuiKey_MouseLeft + button); }

static ImGuiInputEvent* last_event(ImGuiContext& g, ImGuiInputEvent::Type kind, int code)
{
    for (int i = g.InputEvents.Size - 1; i >= 0; i--)
        if (g.InputEvents[i].Kind == kind && g.InputEvents[i].Code == code)
            return &g.InputEvents[i];
    return NULL;
}
static void push_event(ImGuiContext& g, ImGuiInputEvent::Type kind, int code, bool down, float x = 0.0f, float y = 0.0f)
{
    ImGuiInputEvent e;
    e.Kind = kind;
    e.Code = code;
    e.Down = down;
    e.X = x;
    e.Y = y;
    e.Source = g.EventMouseSource;
    g.InputEvents.push_back(e);
}

void ImGuiIO::AddKeyEvent(ImGuiKey key, bool down)
{
    if (key == ImGuiKey_None || !is_named(key))
        return;
    const ImGuiInputEvent* e = last_event(*Ctx, ImGuiInputEvent::Key, key);
    if ((e ? e->Down : key_data(key)->Down) != down)
        push_event(*Ctx, ImGuiInputEvent::Key, key, down);
}
void ImGuiIO::AddMousePosEvent(float x, float y)
{
    const ImVec2 p(x > -FLT_MAX ? ImFloor(x) : x, y > -FLT_MAX ? ImFloor(y) : y);
    const ImGuiInputEvent* e = last_event(*Ctx, ImGuiInputEvent::MousePos, 0);
    if ((e ? ImVec2(e->X, e->Y) : MousePos) != p)
        push_event(*Ctx, ImGuiInputEvent::MousePos, 0, false, p.x, p.y);
}
void ImGuiIO::AddMouseButtonEvent(int button, bool down)
{
    if (button < 0 || button >= 5)
        return;
    const ImGuiInputEvent* e = last_event(*Ctx, ImGuiInputEvent::MouseButton, button);
    if ((e ? e->Down : MouseDown[button]) != down)
        push_event(*Ctx, ImGuiInputEvent::MouseButton, button, down);
}
void ImGuiIO::AddMouseWheelEvent(float x, float y) { if (x != 0.0f || y != 0.0f) push_event(*Ctx, ImGuiInputEvent::MouseWheel, 0, false, x, y); }
void ImGuiIO::AddMouseSourceEvent(ImGuiMouseSource source) { Ctx->EventMouseSource = source; }
void ImGuiIO::AddFocusEvent(bool focused)
{
    const ImGuiInputEvent* e = last_event(*Ctx, ImGuiInputEvent::Focus, 0);
    if ((e ? e->Down : !AppFocusLost) != focused || !focused)
        push_event(*Ctx, ImGuiInputEvent::Focus, 0, focused);
}
void ImGuiIO::AddInputCharacter(unsigned int c) { if (c != 0) push_event(*Ctx, ImGuiInputEvent::Char, (int)c, false); }
void ImGuiIO::AddInputCharactersUTF8(const char* text)
{
    while (*text)
    {
        unsigned int c = 0;
        text += ImTextCharFromUtf8(&c, text, NULL);
        AddInputCharacter(c);
    }
}
void ImGuiIO::ClearEventsQueue() { Ctx->InputEvents.clear(); }
void ImGuiIO::ClearInputKeys()
{
    for (int i = 0; i < ImGuiKey_NamedKey_COUNT; i++)
        if (i < ImGuiKey_MouseLeft - ImGuiKey_NamedKey_BEGIN || i > ImGuiKey_MouseWheelY - ImGuiKey_NamedKey_BEGIN)
            KeysData[i] = KeyData();
    KeyCtrl = KeyShift = KeyAlt = KeySuper = false;
    Ctx->KeyMods = 0;
    InputQueueCharacters.resize(0);
}
void ImGuiIO::ClearInputMouse()
{
    MousePos = ImVec2(-FLT_MAX, -FLT_MAX);
    for (int i = 0; i < 5; i++)
    {
        MouseDown[i] = false;
        MouseDownDuration[i] = MouseDownDurationPrev[i] = -1.0f;
        KeysData[ImGuiKey_MouseLeft - ImGuiKey_NamedKey_BEGIN + i] = KeyData();
    }
    MouseWheel = MouseWheelH = 0.0f;
}

static bool can_type(const ImGuiIO& io, ImGuiKey key)
{
    if (io.KeyCtrl && !io.KeyAlt)
        return false;
    return key == ImGuiKey_Space || (key >= ImGuiKey_0 && key <= ImGuiKey_Z) || (key >= ImGuiKey_Apostrophe && key <= ImGuiKey_GraveAccent) || (key >= ImGuiKey_Keypad0 && key <= ImGuiKey_KeypadAdd) || key == ImGuiKey_KeypadEqual;
}

// Takes the events in. What would be lost within one frame (a click shorter than a frame, moving before a click) waits
// for the next one
static void take_events()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    const bool one_by_one = io.ConfigInputTrickleEventQueue, typing = one_by_one && io.WantTextInput;
    bool moved = false, wheeled = false, keyed = false, other_key = false, typed = false;
    int buttons = 0, n = 0;
    ImU64 keys[4] = {};
    for (; n < g.InputEvents.Size; n++)
    {
        const ImGuiInputEvent& e = g.InputEvents[n];
        if (e.Kind == ImGuiInputEvent::MousePos)
        {
            if (one_by_one && (buttons || wheeled || keyed || typed))
                break;
            io.MousePos = ImVec2(e.X, e.Y);
            io.MouseSource = e.Source;
            moved = true;
        }
        else if (e.Kind == ImGuiInputEvent::MouseButton)
        {
            if (one_by_one && ((buttons & (1 << e.Code)) || wheeled || (e.Source == ImGuiMouseSource_TouchScreen && moved)))
                break;
            io.MouseDown[e.Code] = e.Down;
            io.MouseSource = e.Source;
            buttons |= 1 << e.Code;
        }
        else if (e.Kind == ImGuiInputEvent::MouseWheel)
        {
            if (one_by_one && (moved || buttons))
                break;
            io.MouseWheelH += e.X;
            io.MouseWheel += e.Y;
            io.MouseSource = e.Source;
            wheeled = true;
        }
        else if (e.Kind == ImGuiInputEvent::Key)
        {
            if (io.ConfigFlags & ImGuiConfigFlags_NoKeyboard)
                continue;
            ImGuiIO::KeyData* key = key_data((ImGuiKey)e.Code);
            const int i = key_index((ImGuiKey)e.Code);
            const bool types = can_type(io, (ImGuiKey)e.Code);
            if (one_by_one && key->Down != e.Down && ((keys[i / 64] >> (i % 64) & 1) || buttons))
                break;
            if (typing && typed && !types)
                break;
            key->Down = e.Down;
            keys[i / 64] |= 1ull << (i % 64);
            keyed = true;
            other_key |= typing && !types;
        }
        else if (e.Kind == ImGuiInputEvent::Char)
        {
            if (io.ConfigFlags & ImGuiConfigFlags_NoKeyboard)
                continue;
            if (one_by_one && (buttons || moved || wheeled || other_key))
                break;
            io.InputQueueCharacters.push_back(e.Code <= IM_UNICODE_CODEPOINT_MAX ? (ImWchar)e.Code : IM_UNICODE_CODEPOINT_INVALID);
            typed |= typing;
        }
        else if (e.Kind == ImGuiInputEvent::Focus)
            io.AppFocusLost = !e.Down;
    }
    if (n == g.InputEvents.Size)
        g.InputEvents.resize(0);
    else if (n > 0)
    {
        memmove((void*)g.InputEvents.Data, g.InputEvents.Data + n, (size_t)(g.InputEvents.Size - n) * sizeof(ImGuiInputEvent));
        g.InputEvents.Size -= n;
    }
    if (io.AppFocusLost)
    {
        io.ClearInputKeys();
        io.ClearInputMouse();
    }
}

static void update_keys()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    for (int i = 0; i < 5; i++)
        key_data(mouse_key(i))->Down = io.MouseDown[i];
    key_data(ImGuiKey_MouseWheelX)->Down = io.MouseWheelH != 0.0f;
    key_data(ImGuiKey_MouseWheelY)->Down = io.MouseWheel != 0.0f;
    io.KeyCtrl = key_data(ImGuiMod_Ctrl)->Down;
    io.KeyShift = key_data(ImGuiMod_Shift)->Down;
    io.KeyAlt = key_data(ImGuiMod_Alt)->Down;
    io.KeySuper = key_data(ImGuiMod_Super)->Down;
    g.KeyMods = (io.KeyCtrl ? ImGuiMod_Ctrl : 0) | (io.KeyShift ? ImGuiMod_Shift : 0) | (io.KeyAlt ? ImGuiMod_Alt : 0) | (io.KeySuper ? ImGuiMod_Super : 0);
    for (int i = 0; i < ImGuiKey_NamedKey_COUNT; i++)
    {
        ImGuiIO::KeyData& key = io.KeysData[i];
        key.DownDurationPrev = key.DownDuration;
        key.DownDuration = !key.Down ? -1.0f : key.DownDuration < 0.0f ? 0.0f : key.DownDuration + io.DeltaTime;
        g.KeyOwner[i] = g.KeyOwnerNext[i];
        if (!key.Down)
            g.KeyOwnerNext[i] = ImGuiKeyOwner_NoOwner;
    }
}

static void update_mouse()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    if (ImGui::IsMousePosValid(&io.MousePos))
        io.MousePos = g.MouseLastValidPos = ImFloor(io.MousePos);
    io.MouseDelta = ImGui::IsMousePosValid(&io.MousePos) && ImGui::IsMousePosValid(&io.MousePosPrev) ? io.MousePos - io.MousePosPrev : ImVec2(0, 0);
    const float still = io.MouseSource == ImGuiMouseSource_Mouse ? 2.0f : 3.0f;
    g.MouseStationaryTimer = ImLengthSqr(io.MouseDelta) <= still * still ? g.MouseStationaryTimer + io.DeltaTime : 0.0f;
    if (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)
        g.NavDisableMouseHover = false;
    for (int i = 0; i < 5; i++)
    {
        io.MouseClicked[i] = io.MouseDown[i] && io.MouseDownDuration[i] < 0.0f;
        io.MouseReleased[i] = !io.MouseDown[i] && io.MouseDownDuration[i] >= 0.0f;
        io.MouseClickedCount[i] = 0;
        io.MouseDownDurationPrev[i] = io.MouseDownDuration[i];
        io.MouseDownDuration[i] = !io.MouseDown[i] ? -1.0f : io.MouseDownDuration[i] < 0.0f ? 0.0f : io.MouseDownDuration[i] + io.DeltaTime;
        const ImVec2 from_click = ImGui::IsMousePosValid(&io.MousePos) ? io.MousePos - io.MouseClickedPos[i] : ImVec2(0, 0);
        if (io.MouseClicked[i])
        {
            const bool again = (float)(g.Time - io.MouseClickedTime[i]) < io.MouseDoubleClickTime && ImLengthSqr(from_click) < io.MouseDoubleClickMaxDist * io.MouseDoubleClickMaxDist;
            io.MouseClickedLastCount[i] = again ? io.MouseClickedLastCount[i] + 1 : 1;
            io.MouseClickedCount[i] = io.MouseClickedLastCount[i];
            io.MouseClickedTime[i] = g.Time;
            io.MouseClickedPos[i] = io.MousePos;
            io.MouseDragMaxDistanceSqr[i] = 0.0f;
            g.NavDisableMouseHover = false;
        }
        else if (io.MouseDown[i])
            io.MouseDragMaxDistanceSqr[i] = ImMax(io.MouseDragMaxDistanceSqr[i], ImLengthSqr(from_click));
        io.MouseDoubleClicked[i] = io.MouseClickedCount[i] == 2;
    }
}

// a key somebody took is only theirs
static bool may_use(ImGuiKey key, ImGuiID owner)
{
    if (owner == ImGuiKeyOwner_Any)
        return true;
    const ImGuiID has = GImGui->KeyOwner[key_index(key)];
    return has == owner || has == ImGuiKeyOwner_NoOwner;
}

int ImGui::CalcTypematicRepeatAmount(float t0, float t1, float delay, float rate)
{
    if (t1 == 0.0f)
        return 1;
    if (t0 >= t1)
        return 0;
    if (rate <= 0.0f)
        return t0 < delay && t1 >= delay;
    return (t1 < delay ? -1 : (int)((t1 - delay) / rate)) - (t0 < delay ? -1 : (int)((t0 - delay) / rate));
}

bool ImGui::IsKeyDown(ImGuiKey key, ImGuiID owner) { return is_named(key) && key_data(key)->Down && may_use(key, owner); }
bool ImGui::IsKeyDown(ImGuiKey key) { return IsKeyDown(key, ImGuiKeyOwner_Any); }
bool ImGui::IsKeyPressed(ImGuiKey key, ImGuiInputFlags flags, ImGuiID owner)
{
    if (!is_named(key))
        return false;
    const ImGuiIO& io = GImGui->IO;
    const float t = key_data(key)->DownDuration;
    if (t < 0.0f || !may_use(key, owner))
        return false;
    if (t == 0.0f)
        return true;
    return (flags & ImGuiInputFlags_Repeat) && t > io.KeyRepeatDelay && CalcTypematicRepeatAmount(t - io.DeltaTime, t, io.KeyRepeatDelay, io.KeyRepeatRate) > 0;
}
bool ImGui::IsKeyPressed(ImGuiKey key, bool repeat) { return IsKeyPressed(key, repeat ? ImGuiInputFlags_Repeat : 0, ImGuiKeyOwner_Any); }
bool ImGui::IsKeyReleased(ImGuiKey key) { return is_named(key) && key_data(key)->DownDurationPrev >= 0.0f && !key_data(key)->Down; }
bool ImGui::IsKeyChordPressed(ImGuiKeyChord chord, bool repeat)
{
    return GImGui->KeyMods == (chord & ImGuiMod_Mask_) && IsKeyPressed((ImGuiKey)(chord & ~ImGuiMod_Mask_), repeat);
}
void ImGui::SetKeyOwner(ImGuiKey key, ImGuiID owner, ImGuiInputFlags) { GImGui->KeyOwner[key_index(key)] = GImGui->KeyOwnerNext[key_index(key)] = owner; }
void ImGui::SetItemKeyOwner(ImGuiKey key)
{
    ImGuiContext& g = *GImGui;
    if (g.LastItemData.ID != 0 && (g.HoveredId == g.LastItemData.ID || g.ActiveId == g.LastItemData.ID))
        SetKeyOwner(key, g.LastItemData.ID);
}
float ImGui::GetNavTweakPressedAmount(ImGuiAxis axis)
{
    const ImGuiKey less = axis == ImGuiAxis_X ? ImGuiKey_LeftArrow : ImGuiKey_UpArrow, more = axis == ImGuiAxis_X ? ImGuiKey_RightArrow : ImGuiKey_DownArrow;
    const ImGuiIO& io = GImGui->IO;
    auto amount = [&](ImGuiKey key) { const float t = key_data(key)->DownDuration; return t < 0.0f ? 0.0f : (float)CalcTypematicRepeatAmount(t - io.DeltaTime, t, io.KeyRepeatDelay * 0.72f, io.KeyRepeatRate * 0.30f); };
    return amount(more) - amount(less);
}

bool ImGui::IsMouseDown(ImGuiMouseButton button, ImGuiID owner) { return GImGui->IO.MouseDown[button] && may_use(mouse_key(button), owner); }
bool ImGui::IsMouseDown(ImGuiMouseButton button) { return GImGui->IO.MouseDown[button]; }
bool ImGui::IsMouseClicked(ImGuiMouseButton button, ImGuiInputFlags flags, ImGuiID owner)
{
    const ImGuiIO& io = GImGui->IO;
    const float t = io.MouseDownDuration[button];
    if (t < 0.0f || !may_use(mouse_key(button), owner))
        return false;
    return t == 0.0f || ((flags & ImGuiInputFlags_Repeat) && t > io.KeyRepeatDelay && CalcTypematicRepeatAmount(t - io.DeltaTime, t, io.KeyRepeatDelay, io.KeyRepeatRate) > 0);
}
bool ImGui::IsMouseClicked(ImGuiMouseButton button, bool repeat) { return IsMouseClicked(button, repeat ? ImGuiInputFlags_Repeat : 0, ImGuiKeyOwner_Any); }
bool ImGui::IsMouseReleased(ImGuiMouseButton button) { return GImGui->IO.MouseReleased[button]; }
bool ImGui::IsMouseDoubleClicked(ImGuiMouseButton button, ImGuiID owner) { return GImGui->IO.MouseClickedCount[button] == 2 && may_use(mouse_key(button), owner); }
bool ImGui::IsMouseDoubleClicked(ImGuiMouseButton button) { return GImGui->IO.MouseClickedCount[button] == 2; }
bool ImGui::IsMouseHoveringRect(const ImVec2& min, const ImVec2& max, bool clip)
{
    ImGuiContext& g = *GImGui;
    ImRect r(min, max);
    if (clip && g.CurrentWindow)
        r.ClipWith(g.CurrentWindow->ClipRect);
    const ImVec2 pad = g.Style.TouchExtraPadding;
    return ImRect(r.Min - pad, r.Max + pad).Contains(g.IO.MousePos) && g.MainViewport.GetMainRect().Overlaps(r);
}
bool   ImGui::IsMousePosValid(const ImVec2* p) { if (!p) p = &GImGui->IO.MousePos; return p->x >= -256000.0f && p->y >= -256000.0f; }
ImVec2 ImGui::GetMousePos() { return GImGui->IO.MousePos; }
bool   ImGui::IsMouseDragPastThreshold(ImGuiMouseButton button, float threshold)
{
    const ImGuiIO& io = GImGui->IO;
    threshold = threshold < 0.0f ? io.MouseDragThreshold : threshold;
    return io.MouseDragMaxDistanceSqr[button] >= threshold * threshold;
}
bool   ImGui::IsMouseDragging(ImGuiMouseButton button, float threshold) { return GImGui->IO.MouseDown[button] && IsMouseDragPastThreshold(button, threshold); }
ImVec2 ImGui::GetMouseDragDelta(ImGuiMouseButton button, float threshold)
{
    const ImGuiIO& io = GImGui->IO;
    if ((io.MouseDown[button] || io.MouseReleased[button]) && IsMouseDragPastThreshold(button, threshold) && IsMousePosValid(&io.MousePos) && IsMousePosValid(&io.MouseClickedPos[button]))
        return io.MousePos - io.MouseClickedPos[button];
    return ImVec2(0, 0);
}
void ImGui::ResetMouseDragDelta(ImGuiMouseButton button) { GImGui->IO.MouseClickedPos[button] = GImGui->IO.MousePos; }
ImGuiMouseCursor ImGui::GetMouseCursor() { return GImGui->MouseCursor; }
void ImGui::SetMouseCursor(ImGuiMouseCursor cursor) { GImGui->MouseCursor = cursor; }
void ImGui::SetNextFrameWantCaptureMouse(bool want) { GImGui->WantCaptureMouseNextFrame = want; }

const char* ImGui::GetClipboardText() { ImGuiContext& g = *GImGui; return g.PlatformIO.Platform_GetClipboardTextFn ? g.PlatformIO.Platform_GetClipboardTextFn(&g) : ""; }
void ImGui::SetClipboardText(const char* text) { ImGuiContext& g = *GImGui; if (g.PlatformIO.Platform_SetClipboardTextFn) g.PlatformIO.Platform_SetClipboardTextFn(&g, text); }

//------------------------------------------------------- the frame

static void set_ime_position(ImGuiContext* ctx, ImGuiViewport* viewport, ImGuiPlatformImeData* data);

ImGuiContext* ImGui::CreateContext(ImFontAtlas* atlas)
{
    ImGuiContext* before = GImGui;
    ImGuiContext* ctx = IM_NEW<ImGuiContext>(atlas ? atlas : IM_NEW<ImFontAtlas>());
    GImGui = ctx;
    ImGuiContext& g = *ctx;
    g.PlatformImeDataPrev.InputPos = ImVec2(-1.0f, -1.0f);      // another one, so the first is given
    g.PlatformIO.Platform_SetImeDataFn = set_ime_position;
    g.PlatformIO.Viewports.push_back(&g.MainViewport);
    g.MainViewport.Flags = ImGuiViewportFlags_IsPlatformWindow;
    g.BackgroundDrawList = IM_NEW<ImDrawList>(&g.DrawListSharedData);
    g.ForegroundDrawList = IM_NEW<ImDrawList>(&g.DrawListSharedData);
    g.BackgroundDrawList->_OwnerName = "##Background";
    g.ForegroundDrawList->_OwnerName = "##Foreground";
#ifdef __APPLE__
    g.IO.ConfigMacOSXBehaviors = true;
#endif
    WindowSettingsStartup();
    TableStartup();
    DockStartup();
    g.Initialized = true;
    if (before)
        GImGui = before;
    return ctx;
}

static ImVector<ImGui::SettingsPart> settings_parts;
static void save_settings(const char* path);

void ImGui::DestroyContext(ImGuiContext* ctx)
{
    ImGuiContext* before = GImGui;
    if (ctx == NULL)
        ctx = before;
    if (ctx == NULL)
        return;
    GImGui = ctx;
    ImGuiContext& g = *ctx;
    if (g.SettingsLoaded && g.IO.IniFilename)
        save_settings(g.IO.IniFilename);
    EditShutdown();
    DockShutdown();
    TableShutdown();
    WindowSettingsShutdown();
    settings_parts.clear();
    g.Windows.clear_delete();
    g.TabBars.clear_delete();
    IM_DELETE(g.BackgroundDrawList);
    IM_DELETE(g.ForegroundDrawList);
    IM_DELETE(g.IO.Fonts);
    IM_DELETE(ctx);
    GImGui = before != ctx ? before : NULL;
}
ImGuiContext*    ImGui::GetCurrentContext() { return GImGui; }
void             ImGui::SetCurrentContext(ImGuiContext* ctx) { GImGui = ctx; }
ImGuiIO&         ImGui::GetIO() { return GImGui->IO; }
ImGuiPlatformIO& ImGui::GetPlatformIO() { return GImGui->PlatformIO; }
ImGuiStyle&      ImGui::GetStyle() { return GImGui->Style; }
ImDrawData*      ImGui::GetDrawData() { return GImGui->DrawData.Valid ? &GImGui->DrawData : NULL; }
double           ImGui::GetTime() { return GImGui->Time; }
int              ImGui::GetFrameCount() { return GImGui->FrameCount; }
ImGuiViewport*   ImGui::GetMainViewport() { return &GImGui->MainViewport; }
ImGuiViewport*   ImGui::FindViewportByPlatformHandle(void*) { return &GImGui->MainViewport; }

// drawn in for the first time in this frame
static ImDrawList* fresh_list(ImDrawList* list)
{
    ImGuiContext& g = *GImGui;
    if (list->CmdBuffer.Size == 0)
    {
        list->_ResetForNewFrame();
        list->PushTextureID(g.IO.Fonts->TexID);
        list->PushClipRect(g.MainViewport.Pos, g.MainViewport.Pos + g.MainViewport.Size, false);
    }
    return list;
}
ImDrawList* ImGui::GetBackgroundDrawList(ImGuiViewport*) { return fresh_list(GImGui->BackgroundDrawList); }
ImDrawList* ImGui::GetForegroundDrawList(ImGuiViewport*) { return fresh_list(GImGui->ForegroundDrawList); }

static void set_font(ImFont* font)
{
    ImGuiContext& g = *GImGui;
    g.Font = font;
    g.FontBaseSize = ImMax(1.0f, g.IO.FontGlobalScale * font->FontSize * font->Scale);
    g.FontSize = g.CurrentWindow ? g.CurrentWindow->CalcFontSize() : 0.0f;
    g.FontScale = g.FontSize / font->FontSize;
    g.DrawListSharedData.Font = font;
    g.DrawListSharedData.FontSize = g.FontSize;
    g.DrawListSharedData.FontScale = g.FontScale;
}
static ImFont* default_font() { ImGuiIO& io = GImGui->IO; return io.FontDefault ? io.FontDefault : io.Fonts->Fonts[0]; }

static void update_hovered_and_active()
{
    ImGuiContext& g = *GImGui;
    const float dt = g.IO.DeltaTime;
    if (g.DragDropActive && g.DragDropPayload.SourceId == g.ActiveId)       // it may not be drawn any more
        ImGui::KeepAliveID(g.ActiveId);

    if (!g.HoveredIdPreviousFrame)
        g.HoveredIdTimer = 0.0f;
    if (g.HoveredId)
        g.HoveredIdTimer += dt;
    g.HoveredIdPreviousFrame = g.HoveredId;
    g.HoveredIdPreviousFrameItemCount = 0;
    g.HoveredId = 0;
    g.HoveredIdAllowOverlap = g.HoveredIdIsDisabled = false;

    if (g.ActiveId != 0 && g.ActiveIdIsAlive != g.ActiveId && g.ActiveIdPreviousFrame == g.ActiveId)   // it is gone
        ImGui::ClearActiveID();
    if (g.ActiveId)
        g.ActiveIdTimer += dt;
    g.LastActiveIdTimer += dt;
    g.ActiveIdPreviousFrame = g.ActiveId;
    g.ActiveIdIsAlive = 0;
    g.ActiveIdHasBeenEditedThisFrame = g.ActiveIdIsJustActivated = false;
    if (g.TempInputId != 0 && g.ActiveId != g.TempInputId)
        g.TempInputId = 0;
    if (g.DeactivatedFrame < g.FrameCount)
        g.DeactivatedId = 0;
    g.DeactivatedIsAlive = false;

    // hovered for long enough
    const bool still = g.MouseStationaryTimer >= g.Style.HoverStationaryDelay;
    if (g.HoverItemDelayId == 0)
        g.HoverItemUnlockedStationaryId = 0;
    else if (still)
        g.HoverItemUnlockedStationaryId = g.HoverItemDelayId;
    if (g.HoveredWindow == NULL)
        g.HoverWindowUnlockedStationaryId = 0;
    else if (still)
        g.HoverWindowUnlockedStationaryId = g.HoveredWindow->ID;
    g.HoverItemDelayIdPreviousFrame = g.HoverItemDelayId;
    if (g.HoverItemDelayId != 0)
    {
        g.HoverItemDelayTimer += dt;
        g.HoverItemDelayClearTimer = 0.0f;
        g.HoverItemDelayId = 0;
    }
    else if (g.HoverItemDelayTimer > 0.0f)
    {
        g.HoverItemDelayClearTimer += dt;
        if (g.HoverItemDelayClearTimer >= ImMax(0.25f, dt * 2.0f))
            g.HoverItemDelayTimer = g.HoverItemDelayClearTimer = 0.0f;
    }
}

static void load_settings(const char* path);

void ImGui::NewFrame()
{
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    if (!g.SettingsLoaded)
    {
        if (io.IniFilename)
            load_settings(io.IniFilename);
        g.SettingsLoaded = true;
    }
    if (g.SettingsDirtyTimer > 0.0f && (g.SettingsDirtyTimer -= io.DeltaTime) <= 0.0f)
    {
        g.SettingsDirtyTimer = 0.0f;
        if (io.IniFilename)
            save_settings(io.IniFilename);
        else
            io.WantSaveIniSettings = true;
    }

    g.Time += io.DeltaTime;
    g.WithinFrameScope = true;
    g.FrameCount++;
    g.TooltipCount = g.WindowsBegun = 0;
    g.TooltipPreviousWindow = NULL;
    g.MenusIdSubmittedThisFrame.resize(0);
    g.FramerateTimes[g.FramerateIndex++ % IM_ARRAYSIZE(g.FramerateTimes)] = io.DeltaTime;
    const int frames = ImMin(g.FramerateIndex, IM_ARRAYSIZE(g.FramerateTimes));
    float time = 0.0f;
    for (int i = 0; i < frames; i++)
        time += g.FramerateTimes[i];
    io.Framerate = time > 0.0f ? frames / time : FLT_MAX;
    if (g.FramerateIndex == IM_ARRAYSIZE(g.FramerateTimes) * 2)
        g.FramerateIndex = IM_ARRAYSIZE(g.FramerateTimes);

    take_events();

    ImGuiViewport& v = g.MainViewport;
    v.Size = io.DisplaySize;
    g.WorkInsetMin = g.WorkInsetMinNext;
    g.WorkInsetMax = g.WorkInsetMaxNext;
    g.WorkInsetMinNext = g.WorkInsetMaxNext = ImVec2(0, 0);
    v.WorkPos = v.Pos + g.WorkInsetMin;
    v.WorkSize = ImMax(ImVec2(0, 0), v.Size - g.WorkInsetMin - g.WorkInsetMax);

    io.Fonts->Locked = true;
    ImDrawListSharedData& shared = g.DrawListSharedData;
    shared.ClipRectFullscreen = v.GetMainRect().ToVec4();
    shared.CurveTessellationTol = g.Style.CurveTessellationTol;
    shared.SetCircleTessellationMaxError(g.Style.CircleTessellationMaxError);
    shared.InitialFlags = (g.Style.AntiAliasedLines ? ImDrawListFlags_AntiAliasedLines : 0) | (g.Style.AntiAliasedLinesUseTex ? ImDrawListFlags_AntiAliasedLinesUseTex : 0)
        | (g.Style.AntiAliasedFill ? ImDrawListFlags_AntiAliasedFill : 0) | (io.BackendFlags & ImGuiBackendFlags_RendererHasVtxOffset ? ImDrawListFlags_AllowVtxOffset : 0);
    g.CurrentWindow = NULL;
    set_font(default_font());
    g.DrawData.Valid = false;
    g.BackgroundDrawList->CmdBuffer.resize(0);
    g.ForegroundDrawList->CmdBuffer.resize(0);

    update_hovered_and_active();
    g.DragDropAcceptIdPrev = g.DragDropAcceptIdCurr;
    g.DragDropAcceptIdCurr = 0;
    g.DragDropAcceptIdCurrRectSurface = FLT_MAX;
    g.DragDropWithinSource = g.DragDropWithinTarget = false;
    g.DragDropHoldJustPressedId = 0;

    update_keys();
    NavNewFrame();
    update_mouse();

    for (ImGuiWindow* w : g.Windows)
    {
        w->WasActive = w->Active;
        w->Active = w->WriteAccessed = false;
        w->BeginCount = 0;
    }
    g.MouseCursor = ImGuiMouseCursor_Arrow;
    WindowsNewFrame();
    g.WantCaptureMouseNextFrame = g.WantCaptureKeyboardNextFrame = g.WantTextInputNextFrame = -1;
    g.PlatformImeDataPrev = g.PlatformImeData;
    g.PlatformImeData.WantVisible = false;
    TableNewFrame();

    g.CurrentWindowStack.resize(0);
    g.BeginPopupStack.resize(0);
    g.ItemFlagsStack.resize(0);
    g.ItemFlagsStack.push_back(ImGuiItemFlags_Default_);
    g.CurrentItemFlags = ImGuiItemFlags_Default_;
    g.GroupStack.resize(0);
    DockNewFrame();

    // what is drawn outside any window goes here
    SetNextWindowSize(ImVec2(400, 400), ImGuiCond_FirstUseEver);
    Begin("Debug##Default");
}

void ImGui::EndFrame()
{
    ImGuiContext& g = *GImGui;
    if (g.FrameCountEnded == g.FrameCount)
        return;
    while (g.CurrentWindowStack.Size > 1)       // a forgotten End
        End();
    const ImGuiPlatformImeData& ime = g.PlatformImeData;
    const ImGuiPlatformImeData& was = g.PlatformImeDataPrev;
    if (g.PlatformIO.Platform_SetImeDataFn && (ime.WantVisible != was.WantVisible || ime.InputPos != was.InputPos || ime.InputLineHeight != was.InputLineHeight))
        g.PlatformIO.Platform_SetImeDataFn(&g, &g.MainViewport, &g.PlatformImeData);
    if (g.CurrentWindow && !g.CurrentWindow->WriteAccessed)
        g.CurrentWindow->Active = false;
    End();
    DockEndFrame();

    if (g.DragDropActive)
    {
        const bool source_gone = g.DragDropSourceFrameCount + 1 < g.FrameCount;
        if (g.DragDropPayload.Delivery || (source_gone && ((g.DragDropSourceFlags & ImGuiDragDropFlags_PayloadAutoExpire) || g.DragDropMouseButton == -1 || !IsMouseDown(g.DragDropMouseButton))))
            ClearDragDrop();
        else if (source_gone && !(g.DragDropSourceFlags & ImGuiDragDropFlags_SourceNoPreviewTooltip))
        {
            g.DragDropWithinSource = true;
            SetTooltip("...");
            g.DragDropWithinSource = false;
        }
    }
    g.WithinFrameScope = false;
    g.FrameCountEnded = g.FrameCount;
    WindowsEndFrame();

    g.IO.Fonts->Locked = false;
    g.IO.MousePosPrev = g.IO.MousePos;
    g.IO.AppFocusLost = false;
    g.IO.MouseWheel = g.IO.MouseWheelH = 0.0f;
    g.IO.InputQueueCharacters.resize(0);
}

void ImGui::Render()
{
    ImGuiContext& g = *GImGui;
    EndFrame();
    if (g.FrameCountRendered == g.FrameCount)
        return;
    g.FrameCountRendered = g.FrameCount;
    ImDrawData& data = g.DrawData;
    data.Clear();
    data.Valid = true;
    data.DisplayPos = g.MainViewport.Pos;
    data.DisplaySize = g.MainViewport.Size;
    data.FramebufferScale = g.IO.DisplayFramebufferScale;
    data.OwnerViewport = &g.MainViewport;
    g.MainViewport.DrawData = &data;
    if (g.BackgroundDrawList->CmdBuffer.Size)
        AddDrawListToDrawDataEx(&data, &data.CmdLists, g.BackgroundDrawList);
    WindowsRender();
    if (g.IO.MouseDrawCursor && g.MouseCursor != ImGuiMouseCursor_None)
    {
        const ImVec2 points[] = { ImVec2(0, 0), ImVec2(11, 11), ImVec2(6.5f, 11.5f), ImVec2(9, 17), ImVec2(6.5f, 18), ImVec2(4, 12.5f), ImVec2(0, 16) };
        ImVec2 at[7];
        for (int i = 0; i < 7; i++)
            at[i] = g.IO.MousePos + points[i] * g.Style.MouseCursorScale;
        GetForegroundDrawList()->AddConcavePolyFilled(at, 7, IM_COL32_WHITE);
        GetForegroundDrawList()->AddPolyline(at, 7, IM_COL32_BLACK, ImDrawFlags_Closed, 1.0f);
    }
    if (g.ForegroundDrawList->CmdBuffer.Size)
        AddDrawListToDrawDataEx(&data, &data.CmdLists, g.ForegroundDrawList);
    for (ImDrawList* list : data.CmdLists)
        list->_PopUnusedDrawCmd();
}

//------------------------------------------------------- items

void ImGui::KeepAliveID(ImGuiID id)
{
    ImGuiContext& g = *GImGui;
    if (g.ActiveId == id)
        g.ActiveIdIsAlive = id;
    if (g.DeactivatedId == id)
        g.DeactivatedIsAlive = true;
}

void ImGui::SetActiveID(ImGuiID id, ImGuiWindow* window)
{
    ImGuiContext& g = *GImGui;
    if (g.ActiveId != 0)
    {
        if (g.MovingWindow && g.ActiveId == g.MovingWindow->MoveId)
            g.MovingWindow = NULL;
        g.DeactivatedId = g.ActiveId;
        g.DeactivatedFrame = g.LastItemData.ID == g.ActiveId ? g.FrameCount : g.FrameCount + 1;
        g.DeactivatedWasEdited = g.ActiveIdHasBeenEditedBefore;
        g.DeactivatedIsAlive = g.ActiveIdIsAlive == g.ActiveId;
    }
    g.ActiveIdIsJustActivated = g.ActiveId != id;
    if (g.ActiveIdIsJustActivated)
    {
        g.ActiveIdTimer = 0.0f;
        g.ActiveIdHasBeenPressedBefore = g.ActiveIdHasBeenEditedBefore = false;
        g.ActiveIdMouseButton = -1;
        if (id != 0)
        {
            g.LastActiveId = id;
            g.LastActiveIdTimer = 0.0f;
        }
    }
    g.ActiveId = id;
    g.ActiveIdAllowOverlap = g.ActiveIdNoClearOnFocusLoss = g.ActiveIdHasBeenEditedThisFrame = g.ActiveIdUsesArrows = false;
    g.ActiveIdWindow = window;
    if (id)
    {
        g.ActiveIdIsAlive = id;
        g.ActiveIdSource = g.NavActivateId == id || g.NavJustMovedToId == id ? g.NavInputSource : ImGuiInputSource_Mouse;
    }
}
void ImGui::ClearActiveID() { SetActiveID(0, NULL); }
void ImGui::SetHoveredID(ImGuiID id)
{
    ImGuiContext& g = *GImGui;
    g.HoveredId = id;
    g.HoveredIdAllowOverlap = false;
    if (id != 0 && g.HoveredIdPreviousFrame != id)
        g.HoveredIdTimer = 0.0f;
}
ImGuiID ImGui::GetHoveredID() { ImGuiContext& g = *GImGui; return g.HoveredId ? g.HoveredId : g.HoveredIdPreviousFrame; }
void ImGui::MarkItemEdited(ImGuiID id)
{
    ImGuiContext& g = *GImGui;
    if (g.LastItemData.ItemFlags & ImGuiItemFlags_NoMarkEdited)
        return;
    if (g.ActiveId == id || g.ActiveId == 0)
        g.ActiveIdHasBeenEditedThisFrame = g.ActiveIdHasBeenEditedBefore = true;
    g.LastItemData.StatusFlags |= ImGuiItemStatusFlags_Edited;
}
bool ImGui::IsClippedEx(const ImRect& bb, ImGuiID id)
{
    ImGuiContext& g = *GImGui;
    return !bb.Overlaps(g.CurrentWindow->ClipRect) && (id == 0 || (id != g.ActiveId && id != g.ActiveIdPreviousFrame && id != g.NavId && id != g.NavActivateId));
}
void ImGui::SetLastItemData(ImGuiID id, ImGuiItemFlags flags, ImGuiItemStatusFlags status, const ImRect& rect)
{
    ImGuiLastItemData& last = GImGui->LastItemData;
    last.ID = id;
    last.ItemFlags = flags;
    last.StatusFlags = status;
    last.Rect = last.NavRect = rect;
}

bool ImGui::ItemAdd(const ImRect& bb, ImGuiID id, const ImRect* nav_bb, ImGuiItemFlags extra_flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    ImGuiLastItemData& last = g.LastItemData;
    last.ID = id;
    last.Rect = bb;
    last.NavRect = nav_bb ? *nav_bb : bb;
    last.ItemFlags = g.CurrentItemFlags | extra_flags;
    last.StatusFlags = 0;
    if (id != 0)
    {
        KeepAliveID(id);
        if (!(last.ItemFlags & ImGuiItemFlags_NoNav))
        {
            window->DC.HasNavItems = true;
            NavAddItem(window, id, last.NavRect, last.ItemFlags);
        }
        if (g.TestEngineHookItems && GTestItemAdd)
            GTestItemAdd(id, last.NavRect);
        if (g.DeactivatedId == id)
            g.DeactivatedFrame = g.FrameCount;
    }
    g.NextItemData.HasWidth = g.NextItemData.HasOpen = false;
    const bool visible = bb.Overlaps(window->ClipRect);
    if (!visible && IsClippedEx(bb, id))
        return false;
    if (visible)
        last.StatusFlags |= ImGuiItemStatusFlags_Visible;
    if (IsMouseHoveringRect(bb.Min, bb.Max))
        last.StatusFlags |= ImGuiItemStatusFlags_HoveredRect;
    return true;
}

bool ImGui::ItemHoverable(const ImRect& bb, ImGuiID id, ImGuiItemFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (id != 0 && g.HoveredIdPreviousFrame == id && !(flags & ImGuiItemFlags_AllowDuplicateId) && ++g.HoveredIdPreviousFrameItemCount >= 2 && g.FanConflictId != id)
    {
        g.FanConflictId = id;
        ImStrncpy(g.FanConflictWindow, window->Name, IM_ARRAYSIZE(g.FanConflictWindow));
    }
    if (g.HoveredWindow != window || !IsMouseHoveringRect(bb.Min, bb.Max))
        return false;
    if (g.HoveredId != 0 && g.HoveredId != id && !g.HoveredIdAllowOverlap)
        return false;
    if (g.ActiveId != 0 && g.ActiveId != id && !g.ActiveIdAllowOverlap)
        return false;
    if (!(flags & ImGuiItemFlags_NoWindowHoverableCheck) && !IsWindowContentHoverable(window))
    {
        g.HoveredIdIsDisabled = true;
        return false;
    }
    if (id != 0)
    {
        if (g.DragDropActive && g.DragDropPayload.SourceId == id && !(g.DragDropSourceFlags & ImGuiDragDropFlags_SourceNoDisableHover))
            return false;
        SetHoveredID(id);
        if (flags & ImGuiItemFlags_AllowOverlap)
        {
            g.HoveredIdAllowOverlap = true;
            if (g.HoveredIdPreviousFrame != id)
                return false;
        }
    }
    if (flags & ImGuiItemFlags_Disabled)
    {
        if (g.ActiveId == id && id != 0)
            ClearActiveID();
        g.HoveredIdIsDisabled = true;
        return false;
    }
    return !g.NavDisableMouseHover || (flags & ImGuiItemFlags_NoNavDisableMouseHover);
}

static ImGuiHoveredFlags with_tooltip_flags(ImGuiHoveredFlags flags, ImGuiHoveredFlags shared)
{
    const ImGuiHoveredFlags delays = ImGuiHoveredFlags_DelayNone | ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_DelayNormal;
    return flags | (flags & delays ? shared & ~delays : shared);
}

bool ImGui::IsItemHovered(ImGuiHoveredFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    const ImGuiLastItemData& last = g.LastItemData;
    if (g.NavDisableMouseHover && g.NavCursorVisible && !(flags & ImGuiHoveredFlags_NoNavOverride))    // the keyboard is on it
    {
        if (!IsItemFocused() || ((last.ItemFlags & ImGuiItemFlags_Disabled) && !(flags & ImGuiHoveredFlags_AllowWhenDisabled)))
            return false;
        if (flags & ImGuiHoveredFlags_ForTooltip)
            flags = with_tooltip_flags(flags, g.Style.HoverFlagsForTooltipNav);
    }
    else
    {
        if (!(last.StatusFlags & ImGuiItemStatusFlags_HoveredRect))
            return false;
        if (flags & ImGuiHoveredFlags_ForTooltip)
            flags = with_tooltip_flags(flags, g.Style.HoverFlagsForTooltipMouse);
        if (g.HoveredWindow != window && !(last.StatusFlags & ImGuiItemStatusFlags_HoveredWindow) && !(flags & ImGuiHoveredFlags_AllowWhenOverlappedByWindow))
            return false;
        if (!(flags & ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) && g.ActiveId != 0 && g.ActiveId != last.ID && !g.ActiveIdAllowOverlap && g.ActiveId != window->MoveId && g.ActiveId != window->TabId)
            return false;
        if (!IsWindowContentHoverable(window, flags) && !(last.ItemFlags & ImGuiItemFlags_NoWindowHoverableCheck))
            return false;
        if ((last.ItemFlags & ImGuiItemFlags_Disabled) && !(flags & ImGuiHoveredFlags_AllowWhenDisabled))
            return false;
        if (last.ID == window->MoveId && window->WriteAccessed)     // the title bar, only right after Begin
            return false;
        if ((last.ItemFlags & ImGuiItemFlags_AllowOverlap) && last.ID != 0 && !(flags & ImGuiHoveredFlags_AllowWhenOverlappedByItem) && g.HoveredIdPreviousFrame != last.ID)
            return false;
    }
    const float delay = flags & ImGuiHoveredFlags_DelayNormal ? g.Style.HoverDelayNormal : flags & ImGuiHoveredFlags_DelayShort ? g.Style.HoverDelayShort : 0.0f;
    if (delay > 0.0f || (flags & ImGuiHoveredFlags_Stationary))
    {
        const ImGuiID id = last.ID != 0 ? last.ID : window->GetIDFromPos(last.Rect.Min);
        if ((flags & ImGuiHoveredFlags_NoSharedDelay) && g.HoverItemDelayIdPreviousFrame != id)
            g.HoverItemDelayTimer = 0.0f;
        g.HoverItemDelayId = id;
        if ((flags & ImGuiHoveredFlags_Stationary) && g.HoverItemUnlockedStationaryId != id)
            return false;
        if (g.HoverItemDelayTimer < delay)
            return false;
    }
    return true;
}

bool ImGui::IsItemActive() { ImGuiContext& g = *GImGui; return g.ActiveId != 0 && g.ActiveId == g.LastItemData.ID; }
bool ImGui::IsItemFocused() { ImGuiContext& g = *GImGui; return g.NavId != 0 && g.NavId == g.LastItemData.ID; }
bool ImGui::IsItemClicked(ImGuiMouseButton button) { return IsMouseClicked(button) && IsItemHovered(); }
bool ImGui::IsItemVisible() { return (GImGui->LastItemData.StatusFlags & ImGuiItemStatusFlags_Visible) != 0; }
bool ImGui::IsItemEdited() { return (GImGui->LastItemData.StatusFlags & ImGuiItemStatusFlags_Edited) != 0; }
bool ImGui::IsItemToggledOpen() { return (GImGui->LastItemData.StatusFlags & ImGuiItemStatusFlags_ToggledOpen) != 0; }
bool ImGui::IsItemActivated() { ImGuiContext& g = *GImGui; return g.ActiveId != 0 && g.ActiveId == g.LastItemData.ID && g.ActiveIdPreviousFrame != g.ActiveId; }
bool ImGui::IsItemDeactivated()
{
    ImGuiContext& g = *GImGui;
    if (g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HasDeactivated)
        return (g.LastItemData.StatusFlags & ImGuiItemStatusFlags_Deactivated) != 0;
    return g.DeactivatedId != 0 && g.DeactivatedId == g.LastItemData.ID && g.DeactivatedFrame >= g.FrameCount;
}
bool ImGui::IsItemDeactivatedAfterEdit() { return IsItemDeactivated() && GImGui->DeactivatedWasEdited; }
bool ImGui::IsAnyItemHovered() { return GImGui->HoveredId != 0 || GImGui->HoveredIdPreviousFrame != 0; }
bool ImGui::IsAnyItemActive() { return GImGui->ActiveId != 0; }
ImGuiID ImGui::GetItemID() { return GImGui->LastItemData.ID; }
ImVec2 ImGui::GetItemRectMin() { return GImGui->LastItemData.Rect.Min; }
ImVec2 ImGui::GetItemRectMax() { return GImGui->LastItemData.Rect.Max; }
void ImGui::SetNextItemOpen(bool open, ImGuiCond cond)
{
    auto& next = GImGui->NextItemData;
    next.HasOpen = true;
    next.OpenVal = open;
    next.OpenCond = cond ? cond : ImGuiCond_Always;
}

void ImGui::PushItemFlag(ImGuiItemFlags flag, bool on)
{
    ImGuiContext& g = *GImGui;
    g.CurrentItemFlags = on ? g.CurrentItemFlags | flag : g.CurrentItemFlags & ~flag;
    g.ItemFlagsStack.push_back(g.CurrentItemFlags);
}
void ImGui::PopItemFlag()
{
    ImGuiContext& g = *GImGui;
    if (g.ItemFlagsStack.Size <= 1)
        return;
    g.ItemFlagsStack.pop_back();
    g.CurrentItemFlags = g.ItemFlagsStack.back();
}
void ImGui::BeginDisabled(bool disabled)
{
    ImGuiContext& g = *GImGui;
    const bool was = (g.CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
    if (!was && disabled)
    {
        g.DisabledAlphaBackup = g.Style.Alpha;
        g.Style.Alpha *= g.Style.DisabledAlpha;
    }
    PushItemFlag(ImGuiItemFlags_Disabled, was || disabled);
    g.DisabledStackSize++;
}
void ImGui::EndDisabled()
{
    ImGuiContext& g = *GImGui;
    if (g.DisabledStackSize <= 0)
        return;
    g.DisabledStackSize--;
    const bool was = (g.CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
    PopItemFlag();
    if (was && !(g.CurrentItemFlags & ImGuiItemFlags_Disabled))
        g.Style.Alpha = g.DisabledAlphaBackup;
}

bool ImGui::ButtonBehavior(const ImRect& bb, ImGuiID id, bool* out_hovered, bool* out_held, ImGuiButtonFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    ImGuiItemFlags item_flags = g.LastItemData.ID == id ? g.LastItemData.ItemFlags : g.CurrentItemFlags;
    if (flags & ImGuiButtonFlags_AllowOverlap)
        item_flags |= ImGuiItemFlags_AllowOverlap;
    const bool repeats = (item_flags & ImGuiItemFlags_ButtonRepeat) != 0;
    if (!(flags & ImGuiButtonFlags_MouseButtonMask_))
        flags |= ImGuiButtonFlags_MouseButtonLeft;
    if (!(flags & ImGuiButtonFlags_PressedOnMask_))
        flags |= repeats ? ImGuiButtonFlags_PressedOnClick : ImGuiButtonFlags_PressedOnDefault_;
    if (g.TestEngineHookItems && GTestItemAdd && g.LastItemData.ID != id)
        GTestItemAdd(id, bb);

    // a child window over it does not count
    ImGuiWindow* hovered_window = g.HoveredWindow;
    const bool flatten = (flags & ImGuiButtonFlags_FlattenChildren) && hovered_window && hovered_window->RootWindowDockTree == window->RootWindowDockTree;
    if (flatten)
        g.HoveredWindow = window;
    bool pressed = false, hovered = ItemHoverable(bb, id, item_flags);
    if (g.DragDropActive && (flags & ImGuiButtonFlags_PressedOnDragDropHold) && !(g.DragDropSourceFlags & ImGuiDragDropFlags_SourceNoHoldToOpenOthers) && IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem))
    {
        const float hold = 0.70f;
        hovered = true;
        SetHoveredID(id);
        if (g.HoveredIdTimer - g.IO.DeltaTime <= hold && g.HoveredIdTimer >= hold)
        {
            pressed = true;
            g.DragDropHoldJustPressedId = id;
            FocusWindow(window);
        }
    }
    if (flatten)
        g.HoveredWindow = hovered_window;

    const ImGuiID owner = flags & ImGuiButtonFlags_NoTestKeyOwner ? ImGuiKeyOwner_Any : id;
    auto focus = [&] {
        if (!(flags & ImGuiButtonFlags_NoNavFocus))
        {
            SetNavID(id, window);
            FocusWindow(window);
        }
        else
            FocusWindow(window, ImGuiFocusRequestFlags_RestoreFocusedChild);
    };
    if (hovered)
    {
        int clicked = -1, released = -1;
        for (int b = 0; b < 3; b++)
            if (flags & (ImGuiButtonFlags_MouseButtonLeft << b))
            {
                if (clicked == -1 && IsMouseClicked(b, ImGuiInputFlags_None, owner)) clicked = b;
                if (released == -1 && g.IO.MouseReleased[b] && may_use(mouse_key(b), owner)) released = b;
            }
        if (!(flags & ImGuiButtonFlags_NoKeyModsAllowed) || (!g.IO.KeyCtrl && !g.IO.KeyShift && !g.IO.KeyAlt))
        {
            if (clicked != -1 && g.ActiveId != id)
            {
                if (!(flags & ImGuiButtonFlags_NoSetKeyOwner))
                    SetKeyOwner(mouse_key(clicked), id);
                if (flags & (ImGuiButtonFlags_PressedOnClickRelease | ImGuiButtonFlags_PressedOnClickReleaseAnywhere))
                {
                    SetActiveID(id, window);
                    g.ActiveIdMouseButton = clicked;
                    focus();
                }
                if ((flags & ImGuiButtonFlags_PressedOnClick) || ((flags & ImGuiButtonFlags_PressedOnDoubleClick) && g.IO.MouseClickedCount[clicked] == 2))
                {
                    pressed = true;
                    if (flags & ImGuiButtonFlags_NoHoldingActiveId)
                        ClearActiveID();
                    else
                        SetActiveID(id, window);
                    g.ActiveIdMouseButton = clicked;
                    focus();
                }
            }
            if ((flags & ImGuiButtonFlags_PressedOnRelease) && released != -1)
            {
                if (!(repeats && g.IO.MouseDownDurationPrev[released] >= g.IO.KeyRepeatDelay))
                    pressed = true;
                if (!(flags & ImGuiButtonFlags_NoNavFocus))
                    SetNavID(id, window);
                ClearActiveID();
            }
            if (g.ActiveId == id && repeats && g.ActiveIdMouseButton != -1 && g.IO.MouseDownDuration[g.ActiveIdMouseButton] > 0.0f && IsMouseClicked(g.ActiveIdMouseButton, ImGuiInputFlags_Repeat, owner))
                pressed = true;
        }
        if (pressed)
            g.NavCursorVisible = false;
    }

    // the keyboard
    if (g.NavId == id && g.NavCursorVisible && g.NavDisableMouseHover && !(flags & ImGuiButtonFlags_NoHoveredOnFocus))
        hovered = true;
    if (g.NavActivateDownId == id)
    {
        bool by_key = g.NavActivatePressedId == id;
        if (!by_key && repeats)
        {
            const float t = ImMax(key_data(ImGuiKey_Space)->DownDuration, key_data(ImGuiKey_Enter)->DownDuration);
            by_key = CalcTypematicRepeatAmount(t - g.IO.DeltaTime, t, g.IO.KeyRepeatDelay, g.IO.KeyRepeatRate) > 0;
        }
        if (g.NavActivateId == id || by_key)
        {
            pressed = true;
            SetActiveID(id, window);
            g.ActiveIdSource = g.NavInputSource;
            if (!(flags & ImGuiButtonFlags_NoNavFocus))
                SetNavID(id, window);
        }
    }

    bool held = false;
    if (g.ActiveId == id)
    {
        if (g.ActiveIdSource == ImGuiInputSource_Mouse)
        {
            if (g.ActiveIdIsJustActivated)
                g.ActiveIdClickOffset = g.IO.MousePos - bb.Min;
            const int b = g.ActiveIdMouseButton;
            if (b == -1)
                ClearActiveID();
            else if (IsMouseDown(b, owner))
                held = true;
            else
            {
                const bool on_release = (hovered && (flags & ImGuiButtonFlags_PressedOnClickRelease)) || (flags & ImGuiButtonFlags_PressedOnClickReleaseAnywhere);
                const bool second = (flags & ImGuiButtonFlags_PressedOnDoubleClick) && g.IO.MouseReleased[b] && g.IO.MouseClickedLastCount[b] == 2;
                const bool repeated = repeats && g.IO.MouseDownDurationPrev[b] >= g.IO.KeyRepeatDelay;
                if (on_release && !g.DragDropActive && !second && !repeated && may_use(mouse_key(b), owner))
                    pressed = true;
                ClearActiveID();
            }
            if (!(flags & ImGuiButtonFlags_NoNavFocus))
                g.NavCursorVisible = false;
        }
        else if (g.NavActivateDownId == id)
            held = true;
        else
            ClearActiveID();
        if (pressed)
            g.ActiveIdHasBeenPressedBefore = true;
    }
    if (out_hovered) *out_hovered = hovered;
    if (out_held) *out_held = held;
    return pressed;
}

//------------------------------------------------------- ids

ImGuiID ImGuiWindow::GetID(const char* text, const char* end) { return ImHashStr(text, end ? (size_t)(end - text) : 0, IDStack.back()); }
ImGuiID ImGuiWindow::GetID(const void* p) { return ImHashData(&p, sizeof(void*), IDStack.back()); }
ImGuiID ImGuiWindow::GetID(int n) { return ImHashData(&n, sizeof(n), IDStack.back()); }
ImGuiID ImGuiWindow::GetIDFromPos(const ImVec2& p)
{
    const int at[2] = { (int)(p.x - Pos.x + Scroll.x), (int)(p.y - Pos.y + Scroll.y) };
    return ImHashData(at, sizeof(at), IDStack.back());
}
void ImGui::PushID(const char* id) { ImGuiWindow* w = GImGui->CurrentWindow; w->IDStack.push_back(w->GetID(id)); }
void ImGui::PushID(const char* begin, const char* end) { ImGuiWindow* w = GImGui->CurrentWindow; w->IDStack.push_back(w->GetID(begin, end)); }
void ImGui::PushID(const void* id) { ImGuiWindow* w = GImGui->CurrentWindow; w->IDStack.push_back(w->GetID(id)); }
void ImGui::PushID(int id) { ImGuiWindow* w = GImGui->CurrentWindow; w->IDStack.push_back(w->GetID(id)); }
void ImGui::PushOverrideID(ImGuiID id) { GImGui->CurrentWindow->IDStack.push_back(id); }
void ImGui::PopID() { ImGuiWindow* w = GImGui->CurrentWindow; if (w->IDStack.Size > 1) w->IDStack.pop_back(); }
ImGuiID ImGui::GetID(const char* id) { return GImGui->CurrentWindow->GetID(id); }
ImGuiID ImGui::GetID(const char* begin, const char* end) { return GImGui->CurrentWindow->GetID(begin, end); }
ImGuiID ImGui::GetID(const void* id) { return GImGui->CurrentWindow->GetID(id); }
ImGuiID ImGui::GetID(int id) { return GImGui->CurrentWindow->GetID(id); }

//------------------------------------------------------- where the next item goes

void ImGui::ItemSize(const ImVec2& size, float baseline)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (window->SkipItems)
        return;
    ImGuiWindowTempData& dc = window->DC;
    const float down = baseline >= 0.0f ? ImMax(0.0f, dc.CurrLineTextBaseOffset - baseline) : 0.0f;    // to stand on the line's base line
    const float top = dc.IsSameLine ? dc.CursorPosPrevLine.y : dc.CursorPos.y;
    const float height = ImMax(dc.CurrLineSize.y, dc.CursorPos.y - top + size.y + down);
    dc.CursorPosPrevLine = ImVec2(dc.CursorPos.x + size.x, top);
    dc.CursorPos.x = IM_TRUNC(window->Pos.x + dc.Indent + dc.ColumnsOffset);
    dc.CursorPos.y = IM_TRUNC(top + height + g.Style.ItemSpacing.y);
    dc.CursorMaxPos.x = ImMax(dc.CursorMaxPos.x, dc.CursorPosPrevLine.x);
    dc.CursorMaxPos.y = ImMax(dc.CursorMaxPos.y, dc.CursorPos.y - g.Style.ItemSpacing.y);
    dc.PrevLineSize.y = height;
    dc.CurrLineSize.y = 0.0f;
    dc.PrevLineTextBaseOffset = ImMax(dc.CurrLineTextBaseOffset, baseline);
    dc.CurrLineTextBaseOffset = 0.0f;
    dc.IsSameLine = dc.IsSetPos = false;
    if (dc.Horizontal)
        SameLine();
}
void ImGui::SameLine(float offset, float spacing)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    if (window->SkipItems)
        return;
    ImGuiWindowTempData& dc = window->DC;
    if (offset != 0.0f)
        dc.CursorPos.x = window->Pos.x - window->Scroll.x + offset + ImMax(spacing, 0.0f) + dc.GroupOffset + dc.ColumnsOffset;
    else
        dc.CursorPos.x = dc.CursorPosPrevLine.x + (spacing < 0.0f ? g.Style.ItemSpacing.x : spacing);
    dc.CursorPos.y = dc.CursorPosPrevLine.y;
    dc.CurrLineSize = dc.PrevLineSize;
    dc.CurrLineTextBaseOffset = dc.PrevLineTextBaseOffset;
    dc.IsSameLine = true;
}
void ImGui::NewLine()
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    const bool horizontal = window->DC.Horizontal;
    window->DC.Horizontal = window->DC.IsSameLine = false;
    ItemSize(ImVec2(0, window->DC.CurrLineSize.y > 0.0f ? 0.0f : GImGui->FontSize));
    window->DC.Horizontal = horizontal;
}
void ImGui::Spacing() { if (!GetCurrentWindow()->SkipItems) ItemSize(ImVec2(0, 0)); }
void ImGui::Dummy(const ImVec2& size)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size);
    ItemSize(size);
    ItemAdd(bb, 0);
}
void ImGui::Indent(float by)
{
    ImGuiWindow* window = GetCurrentWindow();
    window->DC.Indent += by != 0.0f ? by : GImGui->Style.IndentSpacing;
    window->DC.CursorPos.x = window->Pos.x + window->DC.Indent + window->DC.ColumnsOffset;
}
void ImGui::Unindent(float by) { Indent(-(by != 0.0f ? by : GImGui->Style.IndentSpacing)); }
void ImGui::AlignTextToFramePadding()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    window->DC.CurrLineSize.y = ImMax(window->DC.CurrLineSize.y, g.FontSize + g.Style.FramePadding.y * 2);
    window->DC.CurrLineTextBaseOffset = ImMax(window->DC.CurrLineTextBaseOffset, g.Style.FramePadding.y);
}

void ImGui::BeginGroup()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    ImGuiWindowTempData& dc = window->DC;
    ImGuiContext::GroupData d;
    d.WindowID = window->ID;
    d.CursorPos = dc.CursorPos;
    d.CursorPosPrevLine = dc.CursorPosPrevLine;
    d.CursorMaxPos = dc.CursorMaxPos;
    d.CurrLineSize = dc.CurrLineSize;
    d.CurrLineTextBaseOffset = dc.CurrLineTextBaseOffset;
    d.Indent = dc.Indent;
    d.GroupOffset = dc.GroupOffset;
    d.IsSameLine = dc.IsSameLine;
    d.HoveredAlive = g.HoveredId != 0;
    d.ActiveAlive = g.ActiveIdIsAlive;
    d.DeactivatedAlive = g.DeactivatedIsAlive;
    g.GroupStack.push_back(d);
    dc.GroupOffset = dc.CursorPos.x - window->Pos.x - dc.ColumnsOffset;
    dc.Indent = dc.GroupOffset;
    dc.CursorMaxPos = dc.CursorPos;
    dc.CurrLineSize = ImVec2(0, 0);
}
// the group is one item now: hovered, active or edited when something in it is
void ImGui::EndGroup()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    ImGuiWindowTempData& dc = window->DC;
    const ImGuiContext::GroupData d = g.GroupStack.back();
    g.GroupStack.pop_back();
    const ImRect bb(d.CursorPos, ImMax(ImMax(dc.CursorMaxPos, g.LastItemData.Rect.Max), d.CursorPos));
    dc.CursorPos = d.CursorPos;
    dc.CursorPosPrevLine = d.CursorPosPrevLine;
    dc.CursorMaxPos = ImMax(d.CursorMaxPos, bb.Max);
    dc.Indent = d.Indent;
    dc.GroupOffset = d.GroupOffset;
    dc.CurrLineSize = d.CurrLineSize;
    dc.IsSameLine = d.IsSameLine;
    dc.CurrLineTextBaseOffset = ImMax(dc.PrevLineTextBaseOffset, d.CurrLineTextBaseOffset);
    ItemSize(bb.GetSize());
    ItemAdd(bb, 0, NULL, ImGuiItemFlags_NoTabStop);
    const bool has_active = g.ActiveId && d.ActiveAlive != g.ActiveId && g.ActiveIdIsAlive == g.ActiveId;
    const bool has_deactivated = !d.DeactivatedAlive && g.DeactivatedIsAlive;
    ImGuiLastItemData& last = g.LastItemData;
    if (has_active)
        last.ID = g.ActiveId;
    else if (has_deactivated)
        last.ID = g.DeactivatedId;
    last.Rect = bb;
    if (!d.HoveredAlive && g.HoveredId != 0)
        last.StatusFlags |= ImGuiItemStatusFlags_HoveredWindow;
    if (has_active && g.ActiveIdHasBeenEditedThisFrame)
        last.StatusFlags |= ImGuiItemStatusFlags_Edited;
    last.StatusFlags |= ImGuiItemStatusFlags_HasDeactivated | (has_deactivated ? ImGuiItemStatusFlags_Deactivated : 0);
}

void ImGui::SeparatorEx(ImGuiSeparatorFlags flags, float thickness)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return;
    ImGuiWindowTempData& dc = window->DC;
    if (flags & ImGuiSeparatorFlags_Vertical)
    {
        const ImRect bb(dc.CursorPos, dc.CursorPos + ImVec2(thickness, dc.CurrLineSize.y));
        ItemSize(ImVec2(thickness, 0.0f));
        if (ItemAdd(bb, 0))
            window->DrawList->AddRectFilled(bb.Min, bb.Max, GetColorU32(ImGuiCol_Separator));
        return;
    }
    const bool all_columns = (flags & ImGuiSeparatorFlags_SpanAllColumns) && dc.CurrentColumns;
    const float x1 = all_columns ? window->Pos.x + dc.Indent : dc.CursorPos.x, x2 = all_columns ? window->Pos.x + window->Size.x : window->WorkRect.Max.x;
    if (all_columns)
        PushColumnsBackground();
    const ImRect bb(x1, dc.CursorPos.y, x2, dc.CursorPos.y + thickness);
    ItemSize(ImVec2(0.0f, thickness == 1.0f ? 0.0f : thickness));       // a thin line takes no room
    if (ItemAdd(bb, 0))
        window->DrawList->AddRectFilled(bb.Min, bb.Max, GetColorU32(ImGuiCol_Separator));
    if (all_columns)
        PopColumnsBackground();
}
void ImGui::Separator()
{
    ImGuiWindow* window = GImGui->CurrentWindow;
    if (!window->SkipItems)
        SeparatorEx(window->DC.Horizontal ? ImGuiSeparatorFlags_Vertical : ImGuiSeparatorFlags_Horizontal | (window->DC.CurrentColumns ? ImGuiSeparatorFlags_SpanAllColumns : 0));
}

ImVec2 ImGui::GetContentRegionAvail()
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    return (window->DC.CurrentColumns || g.CurrentTable ? window->WorkRect.Max : window->ContentRegionRect.Max) - window->DC.CursorPos;
}
ImVec2 ImGui::GetContentRegionMax() { return GetContentRegionAvail() + GetCursorScreenPos() - GetWindowPos(); }
ImVec2 ImGui::GetWindowContentRegionMin() { ImGuiWindow* w = GImGui->CurrentWindow; return w->ContentRegionRect.Min - w->Pos; }
ImVec2 ImGui::GetWindowContentRegionMax() { ImGuiWindow* w = GImGui->CurrentWindow; return w->ContentRegionRect.Max - w->Pos; }
ImVec2 ImGui::GetCursorScreenPos() { return GImGui->CurrentWindow->DC.CursorPos; }
void   ImGui::SetCursorScreenPos(const ImVec2& pos) { ImGuiWindow* w = GetCurrentWindow(); w->DC.CursorPos = pos; w->DC.IsSetPos = true; }
ImVec2 ImGui::GetCursorPos() { ImGuiWindow* w = GImGui->CurrentWindow; return w->DC.CursorPos - w->Pos + w->Scroll; }
float  ImGui::GetCursorPosX() { return GetCursorPos().x; }
float  ImGui::GetCursorPosY() { return GetCursorPos().y; }
void   ImGui::SetCursorPos(const ImVec2& p) { ImGuiWindow* w = GetCurrentWindow(); SetCursorScreenPos(w->Pos - w->Scroll + p); }
void   ImGui::SetCursorPosX(float x) { SetCursorPos(ImVec2(x, GetCursorPosY())); }
void   ImGui::SetCursorPosY(float y) { SetCursorPos(ImVec2(GetCursorPosX(), y)); }
ImVec2 ImGui::GetCursorStartPos() { ImGuiWindow* w = GImGui->CurrentWindow; return w->DC.CursorStartPos - w->Pos; }

void ImGui::PushItemWidth(float width)
{
    ImGuiWindow* window = GImGui->CurrentWindow;
    window->DC.ItemWidthStack.push_back(window->DC.ItemWidth);
    window->DC.ItemWidth = width == 0.0f ? window->ItemWidthDefault : width;
    GImGui->NextItemData.HasWidth = false;
}
void ImGui::PushMultiItemsWidths(int components, float full)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindowTempData& dc = g.CurrentWindow->DC;
    dc.ItemWidthStack.push_back(dc.ItemWidth);
    const float widths = full - g.Style.ItemInnerSpacing.x * (components - 1);
    float end = widths;
    for (int i = components - 1; i > 0; i--)
    {
        const float begin = IM_TRUNC(widths * i / components);
        dc.ItemWidthStack.push_back(ImMax(end - begin, 1.0f));
        end = begin;
    }
    dc.ItemWidth = ImMax(end, 1.0f);
    g.NextItemData.HasWidth = false;
}
void ImGui::PopItemWidth()
{
    ImGuiWindowTempData& dc = GImGui->CurrentWindow->DC;
    if (dc.ItemWidthStack.Size == 0)
        return;
    dc.ItemWidth = dc.ItemWidthStack.back();
    dc.ItemWidthStack.pop_back();
}
void  ImGui::SetNextItemWidth(float width) { GImGui->NextItemData.HasWidth = true; GImGui->NextItemData.Width = width; }
float ImGui::CalcItemWidth()
{
    ImGuiContext& g = *GImGui;
    float w = g.NextItemData.HasWidth ? g.NextItemData.Width : g.CurrentWindow->DC.ItemWidth;
    if (w < 0.0f)
        w = ImMax(1.0f, GetContentRegionAvail().x + w);
    return IM_TRUNC(w);
}
ImVec2 ImGui::CalcItemSize(ImVec2 size, float default_w, float default_h)
{
    const ImVec2 room = size.x < 0.0f || size.y < 0.0f ? GetContentRegionAvail() : ImVec2(0, 0);
    if (size.x <= 0.0f)
        size.x = size.x == 0.0f ? default_w : ImMax(4.0f, room.x + size.x);
    if (size.y <= 0.0f)
        size.y = size.y == 0.0f ? default_h : ImMax(4.0f, room.y + size.y);
    return size;
}
void ImGui::PushTextWrapPos(float x) { ImGuiWindowTempData& dc = GImGui->CurrentWindow->DC; dc.TextWrapPosStack.push_back(dc.TextWrapPos); dc.TextWrapPos = x; }
void ImGui::PopTextWrapPos()
{
    ImGuiWindowTempData& dc = GImGui->CurrentWindow->DC;
    if (dc.TextWrapPosStack.Size == 0)
        return;
    dc.TextWrapPos = dc.TextWrapPosStack.back();
    dc.TextWrapPosStack.pop_back();
}
float ImGui::CalcWrapWidthForPos(const ImVec2& pos, float wrap_x)
{
    if (wrap_x < 0.0f)
        return 0.0f;
    ImGuiWindow* window = GImGui->CurrentWindow;
    return ImMax((wrap_x == 0.0f ? window->WorkRect.Max.x : wrap_x + window->Pos.x - window->Scroll.x) - pos.x, 1.0f);
}
float ImGui::GetTextLineHeight() { return GImGui->FontSize; }
float ImGui::GetTextLineHeightWithSpacing() { return GImGui->FontSize + GImGui->Style.ItemSpacing.y; }
float ImGui::GetFrameHeight() { return GImGui->FontSize + GImGui->Style.FramePadding.y * 2.0f; }
float ImGui::GetFrameHeightWithSpacing() { return GetFrameHeight() + GImGui->Style.ItemSpacing.y; }

void ImGui::PushClipRect(const ImVec2& min, const ImVec2& max, bool intersect)
{
    ImGuiWindow* window = GetCurrentWindow();
    window->DrawList->PushClipRect(min, max, intersect);
    window->ClipRect = window->DrawList->_ClipRectStack.back();
}
void ImGui::PopClipRect()
{
    ImGuiWindow* window = GetCurrentWindow();
    window->DrawList->PopClipRect();
    window->ClipRect = window->DrawList->_ClipRectStack.back();
}
// the channel that is chosen next begins with this
void ImGui::SetWindowClipRectBeforeSetChannel(ImGuiWindow* window, const ImRect& rect)
{
    const ImVec4 r = rect.ToVec4();
    window->ClipRect = rect;
    window->DrawList->_CmdHeader.ClipRect = r;
    window->DrawList->_ClipRectStack.back() = r;
}

//------------------------------------------------------- fonts, colours, style

ImFont* ImGui::GetFont() { return GImGui->Font; }
float   ImGui::GetFontSize() { return GImGui->FontSize; }
void    ImGui::PushFont(ImFont* font)
{
    ImGuiContext& g = *GImGui;
    font = font ? font : default_font();
    g.FontStack.push_back(font);
    set_font(font);
    g.CurrentWindow->DrawList->_SetTextureID(font->ContainerAtlas->TexID);
}
void    ImGui::PopFont()
{
    ImGuiContext& g = *GImGui;
    if (g.FontStack.Size == 0)
        return;
    g.FontStack.pop_back();
    ImFont* font = g.FontStack.Size ? g.FontStack.back() : default_font();
    set_font(font);
    g.CurrentWindow->DrawList->_SetTextureID(font->ContainerAtlas->TexID);
}

ImU32 ImGui::GetColorU32(ImGuiCol i, float times) { ImGuiStyle& s = GImGui->Style; ImVec4 c = s.Colors[i]; c.w *= s.Alpha * times; return ColorConvertFloat4ToU32(c); }
ImU32 ImGui::GetColorU32(const ImVec4& col) { ImVec4 c = col; c.w *= GImGui->Style.Alpha; return ColorConvertFloat4ToU32(c); }
ImU32 ImGui::GetColorU32(ImU32 col, float times)
{
    times *= GImGui->Style.Alpha;
    if (times >= 1.0f)
        return col;
    return (col & ~IM_COL32_A_MASK) | ((ImU32)((col >> IM_COL32_A_SHIFT) * times) << IM_COL32_A_SHIFT);
}
const ImVec4& ImGui::GetStyleColorVec4(ImGuiCol i) { return GImGui->Style.Colors[i]; }

void ImGui::PushStyleColor(ImGuiCol i, const ImVec4& col)
{
    ImGuiContext& g = *GImGui;
    ImGuiContext::ColorMod mod;
    mod.Col = i;
    mod.Old = g.Style.Colors[i];
    g.ColorStack.push_back(mod);
    g.Style.Colors[i] = col;
}
void ImGui::PushStyleColor(ImGuiCol i, ImU32 col) { PushStyleColor(i, ColorConvertU32ToFloat4(col)); }
void ImGui::PopStyleColor(int count)
{
    ImGuiContext& g = *GImGui;
    for (; count > 0 && g.ColorStack.Size > 0; count--)
    {
        g.Style.Colors[g.ColorStack.back().Col] = g.ColorStack.back().Old;
        g.ColorStack.pop_back();
    }
}

#define F(m) { 1, (int)offsetof(ImGuiStyle, m) }
#define V(m) { 2, (int)offsetof(ImGuiStyle, m) }
static const struct { int Count, At; } style_vars[] =       // as in ImGuiStyleVar_
{
    F(Alpha), F(DisabledAlpha), V(WindowPadding), F(WindowRounding), F(WindowBorderSize), V(WindowMinSize), V(WindowTitleAlign),
    F(ChildRounding), F(ChildBorderSize), F(PopupRounding), F(PopupBorderSize), V(FramePadding), F(FrameRounding), F(FrameBorderSize),
    V(ItemSpacing), V(ItemInnerSpacing), F(IndentSpacing), V(CellPadding), F(ScrollbarSize), F(ScrollbarRounding), F(GrabMinSize),
    F(GrabRounding), F(TabRounding), F(TabBorderSize), F(TabBarBorderSize), F(TabBarOverlineSize), F(TableAngledHeadersAngle),
    V(TableAngledHeadersTextAlign), V(ButtonTextAlign), V(SelectableTextAlign), F(SeparatorTextBorderSize), V(SeparatorTextAlign),
    V(SeparatorTextPadding), F(DockingSeparatorSize)
};
#undef F
#undef V
static_assert(IM_ARRAYSIZE(style_vars) == ImGuiStyleVar_COUNT, "one for each ImGuiStyleVar_");
static float* style_var(int i) { return (float*)((char*)&GImGui->Style + style_vars[i].At); }

void ImGui::PushStyleVar(ImGuiStyleVar i, const ImVec2& v)
{
    float* at = style_var(i);
    ImGuiContext::StyleMod mod;
    mod.Var = i;
    mod.Old = ImVec2(at[0], style_vars[i].Count == 2 ? at[1] : 0.0f);
    GImGui->StyleVarStack.push_back(mod);
    at[0] = v.x;
    if (style_vars[i].Count == 2)
        at[1] = v.y;
}
void ImGui::PushStyleVar(ImGuiStyleVar i, float v) { PushStyleVar(i, ImVec2(v, v)); }
void ImGui::PopStyleVar(int count)
{
    ImGuiContext& g = *GImGui;
    for (; count > 0 && g.StyleVarStack.Size > 0; count--)
    {
        const ImGuiContext::StyleMod mod = g.StyleVarStack.back();
        g.StyleVarStack.pop_back();
        float* at = style_var(mod.Var);
        at[0] = mod.Old.x;
        if (style_vars[mod.Var].Count == 2)
            at[1] = mod.Old.y;
    }
}

//------------------------------------------------------- text and frames

const char* ImGui::FindRenderedTextEnd(const char* text, const char* end)       // to ##
{
    const char* p = text;
    while ((end ? p < end : true) && *p && !(p[0] == '#' && p[1] == '#'))
        p++;
    return p;
}
ImVec2 ImGui::CalcTextSize(const char* text, const char* end, bool hide_after_hash, float wrap_width)
{
    ImGuiContext& g = *GImGui;
    if (hide_after_hash)
        end = FindRenderedTextEnd(text, end);
    if (text == end)
        return ImVec2(0.0f, g.FontSize);
    ImVec2 size = g.Font->CalcTextSizeA(g.FontSize, FLT_MAX, wrap_width, text, end, NULL);
    size.x = IM_TRUNC(size.x + 0.99999f);
    return size;
}
void ImGui::RenderText(ImVec2 pos, const char* text, const char* end, bool hide_after_hash)
{
    ImGuiContext& g = *GImGui;
    end = hide_after_hash ? FindRenderedTextEnd(text, end) : end ? end : text + strlen(text);
    if (text != end)
        g.CurrentWindow->DrawList->AddText(g.Font, g.FontSize, pos, GetColorU32(ImGuiCol_Text), text, end);
}
void ImGui::RenderTextWrapped(ImVec2 pos, const char* text, const char* end, float wrap_width)
{
    ImGuiContext& g = *GImGui;
    end = end ? end : text + strlen(text);
    if (text != end)
        g.CurrentWindow->DrawList->AddText(g.Font, g.FontSize, pos, GetColorU32(ImGuiCol_Text), text, end, wrap_width);
}
void ImGui::RenderTextClippedEx(ImDrawList* list, const ImVec2& min, const ImVec2& max, const char* text, const char* end, const ImVec2* known, const ImVec2& align, const ImRect* clip)
{
    ImVec2 pos = min;
    const ImVec2 size = known ? *known : CalcTextSize(text, end, false, 0.0f);
    const ImVec2 a = clip ? clip->Min : min, b = clip ? clip->Max : max;
    const bool cut = pos.x + size.x >= b.x || pos.y + size.y >= b.y || (clip && (pos.x < a.x || pos.y < a.y));
    if (align.x > 0.0f) pos.x = ImMax(pos.x, pos.x + (max.x - pos.x - size.x) * align.x);
    if (align.y > 0.0f) pos.y = ImMax(pos.y, pos.y + (max.y - pos.y - size.y) * align.y);
    const ImVec4 r(a.x, a.y, b.x, b.y);
    list->AddText(NULL, 0.0f, pos, GetColorU32(ImGuiCol_Text), text, end, 0.0f, cut ? &r : NULL);
}
void ImGui::RenderTextClipped(const ImVec2& min, const ImVec2& max, const char* text, const char* end, const ImVec2* known, const ImVec2& align, const ImRect* clip)
{
    end = FindRenderedTextEnd(text, end);
    if (text != end)
        RenderTextClippedEx(GImGui->CurrentWindow->DrawList, min, max, text, end, known, align, clip);
}
void ImGui::RenderTextEllipsis(ImDrawList* list, const ImVec2& min, const ImVec2& max, float clip_max_x, float ellipsis_max_x, const char* text, const char* end, const ImVec2* known)
{
    if (end == NULL)
        end = FindRenderedTextEnd(text);
    const ImVec2 size = known ? *known : CalcTextSize(text, end, false, 0.0f);
    if (size.x <= max.x - min.x)
    {
        RenderTextClippedEx(list, min, ImVec2(clip_max_x, max.y), text, end, &size);
        return;
    }
    ImFont* font = list->_Data->Font;
    const float font_size = list->_Data->FontSize, scale = list->_Data->FontScale, dots = font->EllipsisWidth * scale;
    const char* cut = NULL;
    float width = font->CalcTextSizeA(font_size, ImMax(ImMax(max.x, ellipsis_max_x) - dots - min.x, 1.0f), 0.0f, text, end, &cut).x;
    if (cut == text && cut < end)       // one letter at least
    {
        unsigned int c;
        cut = text + ImTextCharFromUtf8(&c, text, end);
        width = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, text, cut).x;
    }
    while (cut > text && ImCharIsBlankA(cut[-1]))
    {
        cut--;
        width -= font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, cut, cut + 1).x;
    }
    RenderTextClippedEx(list, min, ImVec2(clip_max_x, max.y), text, cut, &size);
    ImVec2 pos = ImTrunc(ImVec2(min.x + width, min.y));
    if (pos.x + dots <= ellipsis_max_x)
        for (int i = 0; i < font->EllipsisCharCount; i++, pos.x += font->EllipsisCharStep * scale)
            font->RenderChar(list, font_size, pos, GetColorU32(ImGuiCol_Text), font->EllipsisChar);
}
void ImGui::RenderFrameBorder(ImVec2 min, ImVec2 max, float rounding)
{
    ImGuiContext& g = *GImGui;
    const float size = g.Style.FrameBorderSize;
    if (size <= 0.0f)
        return;
    g.CurrentWindow->DrawList->AddRect(min + ImVec2(1, 1), max + ImVec2(1, 1), GetColorU32(ImGuiCol_BorderShadow), rounding, 0, size);
    g.CurrentWindow->DrawList->AddRect(min, max, GetColorU32(ImGuiCol_Border), rounding, 0, size);
}
void ImGui::RenderFrame(ImVec2 min, ImVec2 max, ImU32 fill, bool borders, float rounding)
{
    GImGui->CurrentWindow->DrawList->AddRectFilled(min, max, fill, rounding);
    if (borders)
        RenderFrameBorder(min, max, rounding);
}

//------------------------------------------------------- drag and drop

void ImGui::ClearDragDrop()
{
    ImGuiContext& g = *GImGui;
    g.DragDropActive = false;
    g.DragDropPayload.Clear();
    g.DragDropAcceptFlags = 0;
    g.DragDropAcceptIdCurr = g.DragDropAcceptIdPrev = 0;
    g.DragDropAcceptIdCurrRectSurface = FLT_MAX;
    g.DragDropAcceptFrameCount = -1;
    g.DragDropPayloadBuf.clear();
}
bool ImGui::IsDragDropActive() { return GImGui->DragDropActive; }

bool ImGui::BeginDragDropSource(ImGuiDragDropFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;
    int button = ImGuiMouseButton_Left;
    ImGuiID source, parent = 0;
    if (flags & ImGuiDragDropFlags_SourceExtern)
    {
        source = ImHashStr("#SourceExtern");
        button = g.IO.MouseDown[0] ? 0 : -1;
        KeepAliveID(source);
        SetActiveID(source, NULL);
    }
    else
    {
        source = g.LastItemData.ID;
        if (source != 0)
        {
            if (g.ActiveId != source)
                return false;
            if (g.ActiveIdMouseButton != -1)
                button = g.ActiveIdMouseButton;
            if (!g.IO.MouseDown[button] || window->SkipItems)
                return false;
            g.ActiveIdAllowOverlap = false;
        }
        else        // a text or a picture has no id: it gets one from its place
        {
            if (!(flags & ImGuiDragDropFlags_SourceAllowNullID) || !g.IO.MouseDown[button] || window->SkipItems)
                return false;
            if (!(g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HoveredRect) && (g.ActiveId == 0 || g.ActiveIdWindow != window))
                return false;
            source = g.LastItemData.ID = window->GetIDFromPos(g.LastItemData.Rect.Min);
            KeepAliveID(source);
            const bool hovered = ItemHoverable(g.LastItemData.Rect, source, g.LastItemData.ItemFlags);
            if (hovered && g.IO.MouseClicked[button])
            {
                SetActiveID(source, window);
                FocusWindow(window);
            }
            if (g.ActiveId == source)
                g.ActiveIdAllowOverlap = hovered;
        }
        if (g.ActiveId != source || !IsMouseDragging(button))
            return false;
        parent = window->IDStack.back();
    }
    if (!g.DragDropActive)
    {
        ClearDragDrop();
        g.DragDropPayload.SourceId = source;
        g.DragDropPayload.SourceParentId = parent;
        g.DragDropActive = true;
        g.DragDropSourceFlags = flags;
        g.DragDropMouseButton = button;
        if (source == g.ActiveId)
            g.ActiveIdNoClearOnFocusLoss = true;
    }
    g.DragDropSourceFrameCount = g.FrameCount;
    g.DragDropWithinSource = true;
    if (!(flags & ImGuiDragDropFlags_SourceNoPreviewTooltip))
    {
        BeginTooltip();
        if (g.DragDropAcceptIdPrev && (g.DragDropAcceptFlags & ImGuiDragDropFlags_AcceptNoPreviewTooltip))
        {
            g.CurrentWindow->Hidden = g.CurrentWindow->SkipItems = true;
            g.CurrentWindow->HiddenFramesCanSkipItems = 1;
        }
    }
    if (!(flags & (ImGuiDragDropFlags_SourceNoDisableHover | ImGuiDragDropFlags_SourceExtern)))
        g.LastItemData.StatusFlags &= ~ImGuiItemStatusFlags_HoveredRect;
    return true;
}
void ImGui::EndDragDropSource()
{
    ImGuiContext& g = *GImGui;
    if (!(g.DragDropSourceFlags & ImGuiDragDropFlags_SourceNoPreviewTooltip))
        EndTooltip();
    if (g.DragDropPayload.DataFrameCount == -1)     // nothing was given
        ClearDragDrop();
    g.DragDropWithinSource = false;
}
bool ImGui::SetDragDropPayload(const char* type, const void* data, size_t size, ImGuiCond cond)
{
    ImGuiContext& g = *GImGui;
    ImGuiPayload& payload = g.DragDropPayload;
    if (cond == 0 || cond == ImGuiCond_Always || payload.DataFrameCount == -1)
    {
        ImStrncpy(payload.DataType, type, IM_ARRAYSIZE(payload.DataType));
        g.DragDropPayloadBuf.resize((int)size);
        if (size > 0)
            memcpy(g.DragDropPayloadBuf.Data, data, size);
        payload.Data = size > 0 ? g.DragDropPayloadBuf.Data : NULL;
        payload.DataSize = (int)size;
    }
    payload.DataFrameCount = g.FrameCount;
    return g.DragDropAcceptFrameCount == g.FrameCount || g.DragDropAcceptFrameCount == g.FrameCount - 1;
}

static bool begin_target(const ImRect& bb, ImGuiID id)
{
    ImGuiContext& g = *GImGui;
    ImGuiWindow *window = g.CurrentWindow, *hovered = g.HoveredWindowUnderMovingWindow;
    if (hovered == NULL || window->RootWindowDockTree != hovered->RootWindowDockTree || window->SkipItems || id == g.DragDropPayload.SourceId)
        return false;
    g.DragDropTargetRect = bb;
    g.DragDropTargetClipRect = window->ClipRect;
    g.DragDropTargetId = id;
    g.DragDropWithinTarget = true;
    return true;
}
bool ImGui::BeginDragDropTargetCustom(const ImRect& bb, ImGuiID id) { return GImGui->DragDropActive && IsMouseHoveringRect(bb.Min, bb.Max) && begin_target(bb, id); }
bool ImGui::BeginDragDropTarget()
{
    ImGuiContext& g = *GImGui;
    if (!g.DragDropActive || !(g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HoveredRect))
        return false;
    const ImRect& rect = g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HasDisplayRect ? g.LastItemData.DisplayRect : g.LastItemData.Rect;
    ImGuiID id = g.LastItemData.ID;
    if (id == 0)
        KeepAliveID(id = g.CurrentWindow->GetIDFromPos(rect.Min));
    return begin_target(rect, id);
}
const ImGuiPayload* ImGui::AcceptDragDropPayload(const char* type, ImGuiDragDropFlags flags)
{
    ImGuiContext& g = *GImGui;
    ImGuiPayload& payload = g.DragDropPayload;
    if (type && !payload.IsDataType(type))
        return NULL;
    const bool was = g.DragDropAcceptIdPrev == g.DragDropTargetId;
    const ImRect& r = g.DragDropTargetRect;
    if (r.GetArea() > g.DragDropAcceptIdCurrRectSurface)       // a smaller one inside takes it
        return NULL;
    g.DragDropAcceptFlags = flags;
    g.DragDropAcceptIdCurr = g.DragDropTargetId;
    g.DragDropAcceptIdCurrRectSurface = r.GetArea();
    g.DragDropAcceptFrameCount = g.FrameCount;
    payload.Preview = was;
    if (was && !((flags | g.DragDropSourceFlags) & ImGuiDragDropFlags_AcceptNoDrawDefaultRect))
    {
        ImGuiWindow* window = g.CurrentWindow;
        ImRect bb = r;
        bb.ClipWith(g.DragDropTargetClipRect);
        bb.Expand(3.5f);
        const bool outside = !window->ClipRect.Contains(bb);
        if (outside)
            window->DrawList->PushClipRectFullScreen();
        window->DrawList->AddRect(bb.Min, bb.Max, GetColorU32(ImGuiCol_DragDropTarget), 0.0f, 0, 2.0f);
        if (outside)
            window->DrawList->PopClipRect();
    }
    if ((g.DragDropSourceFlags & ImGuiDragDropFlags_SourceExtern) && g.DragDropMouseButton == -1)
        payload.Delivery = was && g.DragDropSourceFrameCount < g.FrameCount;
    else
        payload.Delivery = was && !IsMouseDown(g.DragDropMouseButton);
    return payload.Delivery || (flags & ImGuiDragDropFlags_AcceptBeforeDelivery) ? &payload : NULL;
}
void ImGui::EndDragDropTarget()
{
    GImGui->DragDropWithinTarget = false;
    if (GImGui->DragDropPayload.Delivery)
        ClearDragDrop();
}
const ImGuiPayload* ImGui::GetDragDropPayload() { ImGuiContext& g = *GImGui; return g.DragDropActive && g.DragDropPayload.DataFrameCount != -1 ? &g.DragDropPayload : NULL; }

//------------------------------------------------------- the settings file

void ImGui::AddSettingsPart(const SettingsPart& part) { settings_parts.push_back(part); }
void ImGui::MarkIniSettingsDirty() { ImGuiContext& g = *GImGui; if (g.SettingsDirtyTimer <= 0.0f) g.SettingsDirtyTimer = g.IO.IniSavingRate; }

#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall MultiByteToWideChar(unsigned int, unsigned long, const char*, int, wchar_t*, int);
static FILE* open_file(const char* path, const wchar_t* mode)
{
    wchar_t wide[1024];
    if (!MultiByteToWideChar(65001, 0, path, -1, wide, IM_ARRAYSIZE(wide)))
        return NULL;
    FILE* f = NULL;
    _wfopen_s(&f, wide, mode);
    return f;
}
#define OPEN(path, mode) open_file(path, L##mode)
#else
#define OPEN(path, mode) fopen(path, mode)
#endif

// [type][name], then lines for whoever keeps that type
static void load_settings(const char* path)
{
    FILE* f = OPEN(path, "rb");
    if (!f)
        return;
    ImVector<char> text;
    char part[4096];
    for (size_t n; (n = fread(part, 1, sizeof(part), f)) > 0;)
    {
        text.resize(text.Size + (int)n);
        memcpy(text.Data + text.Size - n, part, n);
    }
    fclose(f);
    text.push_back(0);

    for (auto& p : settings_parts)
        if (p.Clear)
            p.Clear();
    void* entry = NULL;
    void (*take)(void*, const char*) = NULL;
    for (char *line = text.Data, *next; *line; line = next)
    {
        char* end = line + strcspn(line, "\r\n");
        next = end + strspn(end, "\r\n");
        *end = 0;
        if (line[0] == '[' && end > line && end[-1] == ']')
        {
            end[-1] = 0;
            char* type_end = strchr(line + 1, ']');
            char* name = type_end ? strchr(type_end + 1, '[') : NULL;
            if (!name)
                continue;
            *type_end = 0;
            entry = NULL;
            for (auto& p : settings_parts)
                if (strcmp(p.Type, line + 1) == 0)
                {
                    entry = p.Open(name + 1);
                    take = p.Line;
                }
        }
        else if (entry && *line && *line != ';')
            take(entry, line);
    }
    for (auto& p : settings_parts)
        if (p.Apply)
            p.Apply();
}
static void save_settings(const char* path)
{
    GImGui->SettingsDirtyTimer = 0.0f;
    ImVector<char> text;
    for (auto& p : settings_parts)
        p.Write(&text);
    if (FILE* f = OPEN(path, "wt"))
    {
        fwrite(text.Data, 1, (size_t)text.Size, f);
        fclose(f);
    }
}

//------------------------------------------------------- where the system shows what is being composed (Chinese, Japanese)

#if defined(_WIN32)
#ifdef _MSC_VER
#pragma comment(lib, "imm32")
#endif
static void set_ime_position(ImGuiContext*, ImGuiViewport* viewport, ImGuiPlatformImeData* data)
{
    HWND window = (HWND)viewport->PlatformHandleRaw;
    HIMC ime = window ? ::ImmGetContext(window) : NULL;
    if (!ime)
        return;
    const POINT at = { (LONG)(data->InputPos.x - viewport->Pos.x), (LONG)(data->InputPos.y - viewport->Pos.y) };
    COMPOSITIONFORM text = {};
    text.ptCurrentPos = at;
    text.dwStyle = CFS_FORCE_POSITION;
    ::ImmSetCompositionWindow(ime, &text);
    CANDIDATEFORM list = {};
    list.dwStyle = CFS_CANDIDATEPOS;
    list.ptCurrentPos = at;
    ::ImmSetCandidateWindow(ime, &list);
    ::ImmReleaseContext(window, ime);
}
#else
static void set_ime_position(ImGuiContext*, ImGuiViewport*, ImGuiPlatformImeData*) {}
#endif

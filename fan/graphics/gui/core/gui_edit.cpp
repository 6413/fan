// Text that can be typed in: one line, many lines, numbers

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

//------------------------------------------------------- the text being edited

// One at a time, it stays after the field is left until another one is typed in.
// All positions are bytes and at the beginning of a character
struct ImGuiInputTextState
{
    struct Change { int At, Old, New; char* Text; };   // Text: what was there, then what is there now

    ImGuiID             ID = 0;
    ImGuiInputTextFlags Flags = 0;
    ImVector<char>      Text, Before;                  // Before: as it was when the field was entered
    const char*         Src = NULL;                    // what is shown: Text, or the program's own when it is read only
    int                 Len = 0, Capacity = 0;
    int                 Caret = 0, From = 0, To = 0;   // the selection, To is where the caret is
    float               WantedX = -1.0f;               // up and down try to stay in this column
    ImVector<Change>    Changes;
    int                 Done = 0;                      // changes after this one were undone
    ImVec2              Scroll;
    float               Blink = 0.0f;
    bool                SingleLine = true, Follow = false, Edited = false;
    bool                KeepAllSelected = false;       // until the mouse button is up
    bool                Held = false;                  // it was active when last drawn
    ImGuiID             LeftId = 0;                    // left with something typed that its program may not have yet
    ImVector<char>      LeftText;

    ~ImGuiInputTextState() { forget_from(0); }

    //--- characters
    int next(int i) const
    {
        unsigned int c;
        return i >= Len ? Len : ImMin(Len, i + ImMax(1, ImTextCharFromUtf8(&c, Src + i, Src + Len)));
    }
    int prev(int i) const { return i <= 0 ? 0 : (int)(ImTextFindPreviousUtf8Codepoint(Src, Src + i) - Src); }
    unsigned int at(int i) const
    {
        unsigned int c = 0;
        if (i < Len)
            ImTextCharFromUtf8(&c, Src + i, Src + Len);
        return c;
    }
    int line_begin(int i) const
    {
        while (!SingleLine && i > 0 && Src[i - 1] != '\n')
            i--;
        return SingleLine ? 0 : i;
    }
    int line_end(int i) const
    {
        const char* e = SingleLine ? NULL : (const char*)memchr(Src + i, '\n', (size_t)(Len - i));
        return e ? (int)(e - Src) : Len;
    }

    //--- words. A hidden password is one
    static bool separates(unsigned int c)
    {
        static const unsigned int all[] = { ',', '.', ';', '(', ')', '{', '}', '[', ']', '|', '!', '\\', '/', '\n', '\r',
            0x3001, 0x3002, 0xFF1B, 0xFF08, 0xFF09, 0xFF5B, 0xFF5D, 0x300C, 0x300D, 0xFF5C, 0xFF01, 0xFFE5, 0x30FB, 0xFF0F };
        for (unsigned int a : all)
            if (a == c)
                return true;
        return false;
    }
    bool word_begins(int i) const
    {
        if ((Flags & ImGuiInputTextFlags_Password) || i <= 0)
            return false;
        const unsigned int before = at(prev(i)), now = at(i);
        const bool now_sep = separates(now), before_sep = separates(before);
        return ((ImCharIsBlankW(before) || before_sep) && !now_sep && !ImCharIsBlankW(now)) || (now_sep && !before_sep);
    }
    bool word_ends(int i) const
    {
        if ((Flags & ImGuiInputTextFlags_Password) || i <= 0)
            return false;
        const unsigned int before = at(prev(i)), now = at(i);
        const bool now_sep = separates(now), before_sep = separates(before);
        return (ImCharIsBlankW(now) && !before_sep && !ImCharIsBlankW(before)) || (before_sep && !now_sep);
    }
    int word_left(int i) const  { do i = prev(i); while (i > 0 && !word_begins(i)); return i; }
    int word_right(int i, bool to_end) const { do i = next(i); while (i < Len && !(to_end ? word_ends(i) : word_begins(i))); return i; }

    //--- selection
    bool selected() const { return From != To; }
    int  first() const    { return ImMin(From, To); }
    int  last() const     { return ImMax(From, To); }
    void select_all()     { From = 0; Caret = To = Len; WantedX = -1.0f; }
    void clamp()          { Caret = ImMin(Caret, Len); From = ImMin(From, Len); To = ImMin(To, Len); }
    void wake()           { Blink = -0.30f; Follow = true; }        // seen for a while before it blinks
    void go(int i, bool select)
    {
        if (!select)
            From = i;
        else if (!selected())
            From = Caret;
        Caret = To = i;
        WantedX = -1.0f;
    }

    //--- changes
    void forget_from(int n)
    {
        for (int i = n; i < Changes.Size; i++)
            IM_FREE(Changes[i].Text);
        Changes.resize(n);
        Done = ImMin(Done, n);
    }
    void remember(int at, const char* old_text, int old_len, const char* new_text, int new_len)
    {
        forget_from(Done);
        if (Changes.Size >= 1000)
        {
            IM_FREE(Changes[0].Text);
            Changes.erase(Changes.Data);
        }
        Change c = { at, old_len, new_len, (char*)IM_ALLOC((size_t)(old_len + new_len + 1)) };
        memcpy(c.Text, old_text, (size_t)old_len);
        memcpy(c.Text + old_len, new_text, (size_t)new_len);
        Changes.push_back(c);
        Done = Changes.Size;
    }
    void swap_text(int at, int old_len, const char* text, int new_len)
    {
        if (Len - old_len + new_len + 1 > Text.Size)
            Text.resize(Len - old_len + ImClamp(new_len, 32, ImMax(256, new_len)) + 1);
        Src = Text.Data;
        memmove(Text.Data + at + new_len, Text.Data + at + old_len, (size_t)(Len - at - old_len));
        memcpy(Text.Data + at, text, (size_t)new_len);
        Len += new_len - old_len;
        Text[Len] = 0;
        Edited = true;
    }
    void replace(int at, int old_len, const char* text, int new_len)
    {
        // no room for the new text: only the old one goes
        if (!(Flags & ImGuiInputTextFlags_CallbackResize) && Len - old_len + new_len + 1 > Capacity)
            new_len = 0;
        if (old_len == 0 && new_len == 0)
            return;
        remember(at, Src + at, old_len, text, new_len);
        swap_text(at, old_len, text, new_len);
        go(at + new_len, false);
    }
    void remove_selected() { clamp(); replace(first(), last() - first(), "", 0); }
    void type(const char* text, int len)
    {
        clamp();
        if (selected())
            replace(first(), last() - first(), text, len);
        else if ((Flags & ImGuiInputTextFlags_AlwaysOverwrite) && Caret < Len)
            replace(Caret, next(Caret) - Caret, text, len);
        else
            replace(Caret, 0, text, len);
    }
    void type(unsigned int c)
    {
        char utf8[5];
        ImTextCharToUtf8(utf8, c);
        type(utf8, (int)strlen(utf8));
        wake();
    }
    void undo()
    {
        if (Done == 0)
            return;
        const Change& c = Changes[--Done];
        swap_text(c.At, c.New, c.Text, c.Old);
        go(c.At + c.Old, false);
    }
    void redo()
    {
        if (Done == Changes.Size)
            return;
        const Change& c = Changes[Done++];
        swap_text(c.At, c.Old, c.Text + c.Old, c.New);
        go(c.At + c.New, false);
    }
    // the program wrote into the text: that can be undone too
    void remember_difference(const char* was, int was_len, const char* now, int now_len)
    {
        int a = 0;
        while (a < was_len && a < now_len && was[a] == now[a])
            a++;
        while (was_len > a && now_len > a && was[was_len - 1] == now[now_len - 1])
            was_len--, now_len--;
        if (was_len > a || now_len > a)
            remember(a, was + a, was_len - a, now + a, now_len - a);
    }

    //--- where things are, with the font in use
    static float char_width(unsigned int c)
    {
        ImGuiContext& g = *GImGui;
        return c == '\r' ? 0.0f : g.Font->GetCharAdvance((ImWchar)c) * (g.FontSize / g.Font->FontSize);
    }
    static float width(const char* a, const char* end)
    {
        float w = 0.0f;
        while (a < end)
        {
            unsigned int c = (unsigned char)*a;
            a += c < 0x80 ? 1 : ImMax(1, ImTextCharFromUtf8(&c, a, end));
            w += char_width(c);
        }
        return w;
    }
    int from_mouse(ImVec2 p) const
    {
        const float line = GImGui->FontSize;
        int i = 0;
        if (!SingleLine)
        {
            if (p.y < 0.0f)
                return 0;
            for (float y = line; p.y >= y; y += line)
            {
                const int e = line_end(i);
                if (e == Len)
                    return Len;
                i = e + 1;
            }
        }
        const int end = line_end(i);
        for (float x = 0.0f; i < end; i = next(i))
        {
            const float w = char_width(at(i));
            if (p.x < x + w)
                return p.x < x + w * 0.5f ? i : next(i);
            x += w;
        }
        return end;
    }
    void move_lines(int lines, bool select)
    {
        clamp();
        const bool leaves = !select && selected();
        int i = !leaves ? Caret : lines < 0 ? first() : last();
        const float x = WantedX >= 0.0f && !leaves ? WantedX : width(Src + line_begin(i), Src + i);
        for (; lines != 0; lines += lines < 0 ? 1 : -1)
        {
            const int edge = lines < 0 ? line_begin(i) : line_end(i);
            if (edge == (lines < 0 ? 0 : Len))
                break;
            i = lines < 0 ? line_begin(edge - 1) : edge + 1;
            const int end = line_end(i);
            for (float w = 0.0f; i < end; i = next(i))
                if ((w += char_width(at(i))) > x)
                    break;
        }
        go(i, select);
        WantedX = x;
    }
};

typedef ImGuiInputTextState State;

void ImGuiInputTextCallbackData::DeleteChars(int pos, int count)
{
    memmove(Buf + pos, Buf + pos + count, (size_t)(BufTextLen - pos - count + 1));
    if (CursorPos >= pos + count)
        CursorPos -= count;
    else if (CursorPos >= pos)
        CursorPos = pos;
    SelectionStart = SelectionEnd = CursorPos;
    BufTextLen -= count;
    BufDirty = true;
}

void ImGuiInputTextCallbackData::InsertChars(int pos, const char* text, const char* text_end)
{
    const int len = text_end ? (int)(text_end - text) : (int)strlen(text);
    if (len == 0)
        return;
    if (len + BufTextLen >= BufSize)
    {
        State* s = Ctx->InputTextState;
        if (!(Flags & ImGuiInputTextFlags_CallbackResize) || !s || Buf != s->Text.Data)
            return;
        BufSize = s->Capacity = BufTextLen + ImClamp(len * 4, 32, ImMax(256, len)) + 1;
        s->Text.resize(BufSize + 1);
        s->Src = Buf = s->Text.Data;
    }
    memmove(Buf + pos + len, Buf + pos, (size_t)(BufTextLen - pos));
    memcpy(Buf + pos, text, (size_t)len);
    BufTextLen += len;
    Buf[BufTextLen] = 0;
    if (CursorPos >= pos)
        CursorPos += len;
    SelectionStart = SelectionEnd = CursorPos;
    BufDirty = true;
}

//------------------------------------------------------- the field

// false: this character is not for this field
static bool accept_character(unsigned int& c, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data, bool pasted = false)
{
    if (c < 0x20)
    {
        if (!(c == '\n' && (flags & ImGuiInputTextFlags_Multiline)) && !(c == '\t' && (flags & ImGuiInputTextFlags_AllowTabInput)))
            return false;
    }
    else
    {
        // systems send keys without a letter as these
        if (!pasted && (c == 127 || (c >= 0xE000 && c <= 0xF8FF)))
            return false;
        if (c > 0x10FFFF)
            return false;

        const bool decimal = (flags & ImGuiInputTextFlags_CharsDecimal) != 0, scientific = (flags & ImGuiInputTextFlags_CharsScientific) != 0;
        const bool hex = (flags & ImGuiInputTextFlags_CharsHexadecimal) != 0;
        if ((decimal || scientific || (flags & ImGuiInputTextFlags_LocalizeDecimalPoint)) && c == ',')
            c = '.';
        if ((decimal || scientific || hex) && c >= 0xFF01 && c <= 0xFF5E)      // full width ones
            c = c - 0xFF01 + 0x21;
        const bool digit = c >= '0' && c <= '9', in_number = digit || c == '.' || c == '-' || c == '+' || c == '*' || c == '/';
        if (decimal && !in_number)
            return false;
        if (scientific && !in_number && c != 'e' && c != 'E')
            return false;
        if (hex && !digit && !(c >= 'a' && c <= 'f') && !(c >= 'A' && c <= 'F'))
            return false;
        if ((flags & ImGuiInputTextFlags_CharsUppercase) && c >= 'a' && c <= 'z')
            c -= 'a' - 'A';
        if ((flags & ImGuiInputTextFlags_CharsNoBlank) && ImCharIsBlankW(c))
            return false;
    }
    if (flags & ImGuiInputTextFlags_CallbackCharFilter)
    {
        ImGuiInputTextCallbackData d;
        d.Ctx = GImGui;
        d.EventFlag = ImGuiInputTextFlags_CallbackCharFilter;
        d.EventChar = (ImWchar)c;
        d.Flags = flags;
        d.UserData = user_data;
        if (callback(&d) != 0 || d.EventChar == 0)
            return false;
        c = d.EventChar;
    }
    return true;
}

static void edit_with_mouse(State* s, ImVec2 mouse, bool hovered, bool select_all)
{
    const ImGuiIO& io = GImGui->IO;
    if (select_all)
    {
        s->select_all();
        s->KeepAllSelected = true;
    }
    else if (hovered && io.MouseClickedCount[0] >= 2 && !io.KeyShift)
    {
        const int i = s->from_mouse(mouse);
        s->wake();
        if (io.MouseClickedCount[0] % 2 == 0)       // the word
        {
            const bool begins = i == 0 || s->Src[i - 1] == '\n';
            const int a = begins ? i : s->word_left(i);
            s->go(a, false);
            s->go(s->word_right(a, true), true);
        }
        else                                        // the line, the caret before it to not scroll away
        {
            const int a = s->line_begin(i), e = s->line_end(i);
            s->go(a, false);
            s->go(s->next(e), true);
            if (!s->SingleLine && s->Src[i] != '\n')
            {
                ImSwap(s->From, s->To);
                s->Caret = s->To;
            }
            s->Follow = false;
        }
    }
    else if (io.MouseClicked[0] && !s->KeepAllSelected)
    {
        if (hovered)
        {
            s->go(s->from_mouse(mouse), io.KeyShift);
            s->Blink = -0.30f;
        }
    }
    else if (io.MouseDown[0] && !s->KeepAllSelected && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f))
    {
        s->go(s->from_mouse(mouse), true);
        s->wake();
    }
    if (!io.MouseDown[0])
        s->KeepAllSelected = false;
}

// arrows, home, end, page up and down, delete and backspace. false: none of them
static bool edit_with_keys(State* s, ImGuiWindow* window, int page_lines, bool is_readonly, float& scroll_y)
{
    const ImGuiIO& io = GImGui->IO;
    const float line = GImGui->FontSize;
    const bool mac = io.ConfigMacOSXBehaviors, shift = io.KeyShift, many = !s->SingleLine;
    const bool by_word = mac ? io.KeyAlt : io.KeyCtrl;
    const bool to_edge = mac && io.KeyCtrl && !io.KeySuper && !io.KeyAlt;
    auto pressed = [](ImGuiKey key) { return ImGui::IsKeyPressed(key, true); };

    s->clamp();
    const int at = s->Caret;
    if (pressed(ImGuiKey_LeftArrow))
    {
        if (to_edge)
            s->go(s->line_begin(shift ? at : s->selected() ? s->first() : at), shift);
        else if (!shift && s->selected())
            s->go(s->first(), false);
        else
            s->go(by_word ? s->word_left(at) : s->prev(at), shift);
    }
    else if (pressed(ImGuiKey_RightArrow))
    {
        if (to_edge)
            s->go(s->line_end(shift ? at : s->selected() ? s->first() : at), shift);
        else if (!shift && s->selected())
            s->go(s->last(), false);
        else
            s->go(by_word ? s->word_right(at, mac) : s->next(at), shift);
    }
    else if (many && pressed(ImGuiKey_UpArrow))
    {
        if (io.KeyCtrl && !to_edge)
        {
            ImGui::SetScrollY(window, ImMax(window->Scroll.y - line, 0.0f));
            return true;
        }
        to_edge ? s->go(0, shift) : s->move_lines(-1, shift);
    }
    else if (many && pressed(ImGuiKey_DownArrow))
    {
        if (io.KeyCtrl && !to_edge)
        {
            ImGui::SetScrollY(window, ImMin(window->Scroll.y + line, window->ScrollMax.y));
            return true;
        }
        to_edge ? s->go(s->Len, shift) : s->move_lines(1, shift);
    }
    else if (many && pressed(ImGuiKey_PageUp))
    {
        s->move_lines(-page_lines, shift);
        scroll_y -= page_lines * line;
    }
    else if (many && pressed(ImGuiKey_PageDown))
    {
        s->move_lines(page_lines, shift);
        scroll_y += page_lines * line;
    }
    else if (pressed(ImGuiKey_Home))
        s->go(io.KeyCtrl ? 0 : s->line_begin(shift || !s->selected() ? at : s->first()), shift);
    else if (pressed(ImGuiKey_End))
        s->go(io.KeyCtrl ? s->Len : s->line_end(shift || !s->selected() ? at : s->first()), shift);
    else if (!is_readonly && pressed(ImGuiKey_Delete))
    {
        if (!s->selected())
            s->go(by_word ? s->word_right(at, mac) : s->next(at), true);
        s->remove_selected();
    }
    else if (!is_readonly && pressed(ImGuiKey_Backspace))
    {
        if (!s->selected())
            s->go(by_word ? s->word_left(at) : to_edge ? s->line_begin(at) : s->prev(at), true);
        s->remove_selected();
    }
    else
        return false;
    s->wake();
    return true;
}

static void copy_selected(State* s)
{
    ImGuiContext& g = *GImGui;
    const int a = s->selected() ? s->first() : 0, e = s->selected() ? s->last() : s->Len;
    g.TempBuffer.resize(e - a + 1);
    memcpy(g.TempBuffer.Data, s->Src + a, (size_t)(e - a));
    g.TempBuffer[e - a] = 0;
    ImGui::SetClipboardText(g.TempBuffer.Data);
}

static void paste(State* s, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
    const char* text = ImGui::GetClipboardText();
    if (!text)
        return;
    const char* end = text + strlen(text);
    ImVector<char> good;
    good.reserve((int)(end - text) + 1);
    while (text < end)
    {
        unsigned int c;
        text += ImMax(1, ImTextCharFromUtf8(&c, text, end));
        if (!accept_character(c, flags, callback, user_data, true))
            continue;
        char utf8[5];
        ImTextCharToUtf8(utf8, c);
        for (const char* u = utf8; *u; u++)
            good.push_back(*u);
    }
    if (good.Size == 0)
        return;
    s->type(good.Data, good.Size);
    s->Follow = true;
}

// completion, history, edited, always: at most one of them a frame
static void tell_program(State* s, char* buf, bool is_readonly, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
    ImGuiInputTextCallbackData d;
    if ((flags & ImGuiInputTextFlags_CallbackCompletion) && ImGui::IsKeyChordPressed(ImGuiKey_Tab))
        d.EventFlag = ImGuiInputTextFlags_CallbackCompletion, d.EventKey = ImGuiKey_Tab;
    else if ((flags & ImGuiInputTextFlags_CallbackHistory) && ImGui::IsKeyPressed(ImGuiKey_UpArrow, true))
        d.EventFlag = ImGuiInputTextFlags_CallbackHistory, d.EventKey = ImGuiKey_UpArrow;
    else if ((flags & ImGuiInputTextFlags_CallbackHistory) && ImGui::IsKeyPressed(ImGuiKey_DownArrow, true))
        d.EventFlag = ImGuiInputTextFlags_CallbackHistory, d.EventKey = ImGuiKey_DownArrow;
    else if ((flags & ImGuiInputTextFlags_CallbackEdit) && s->Edited)
        d.EventFlag = ImGuiInputTextFlags_CallbackEdit;
    else if (flags & ImGuiInputTextFlags_CallbackAlways)
        d.EventFlag = ImGuiInputTextFlags_CallbackAlways;
    else
        return;

    s->clamp();
    d.Ctx = GImGui;
    d.Flags = flags;
    d.UserData = user_data;
    d.Buf = is_readonly ? buf : s->Text.Data;
    d.BufTextLen = s->Len;
    d.BufSize = s->Capacity;
    const int caret = d.CursorPos = s->Caret, from = d.SelectionStart = s->From, to = d.SelectionEnd = s->To;
    ImVector<char> was;
    was.resize(s->Len + 1);
    memcpy(was.Data, d.Buf, (size_t)s->Len + 1);

    callback(&d);

    if (d.BufDirty && !is_readonly)
    {
        s->remember_difference(was.Data, was.Size - 1, d.Buf, d.BufTextLen);
        s->Len = d.BufTextLen;
        s->wake();
    }
    if (d.CursorPos != caret || d.BufDirty)
        s->Caret = d.CursorPos, s->Follow = true;
    if (d.SelectionStart != from || d.BufDirty)
        s->From = d.SelectionStart;
    if (d.SelectionEnd != to || d.BufDirty)
        s->To = d.SelectionEnd;
    if (!s->selected())
        s->From = s->To = s->Caret;
    s->clamp();
}

static void draw_field(ImGuiWindow* window, const ImRect& bb, ImGuiID id)
{
    ImGuiContext& g = *GImGui;
    ImVec4 fill = g.Style.Colors[ImGuiCol_FrameBg];
    if (!GSoftWidgets || fill.w <= 0.0f)
    {
        ImGui::RenderFrame(bb.Min, bb.Max, ImGui::GetColorU32(ImGuiCol_FrameBg), true, g.Style.FrameRounding);
        return;
    }
    // a soft field with a line below, the line of the one typed in grows from the middle
    fill.w *= 0.55f;
    ImDrawList* list = window->DrawList;
    list->AddRectFilled(bb.Min, bb.Max, ImGui::GetColorU32(fill), ImMax(g.Style.FrameRounding, 4.0f), ImDrawFlags_RoundCornersTop);
    const float line = ImMax(1.0f, IM_TRUNC(g.FontSize * 0.08f));
    list->AddRectFilled(ImVec2(bb.Min.x, bb.Max.y - line), bb.Max, ImGui::GetColorU32(ImGuiCol_TextDisabled, 0.6f));
    const float focus = ImGui::SoftAnimate(id, g.ActiveId == id ? 1.0f : 0.0f, 16.0f);
    if (focus > 0.0f)
    {
        const float mid = (bb.Min.x + bb.Max.x) * 0.5f, half = bb.GetWidth() * 0.5f * focus;
        list->AddRectFilled(ImVec2(mid - half, bb.Max.y - line * 2.0f), ImVec2(mid + half, bb.Max.y), ImGui::GetColorU32(ImGuiCol_Text, 0.7f));
    }
}

bool ImGui::InputTextEx(const char* label, const char* hint, char* buf, int buf_size, const ImVec2& size_arg, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    ImGuiIO& io = g.IO;
    const ImGuiStyle& style = g.Style;
    const bool is_multiline = (flags & ImGuiInputTextFlags_Multiline) != 0;

    if (is_multiline)
        BeginGroup();
    const ImGuiID id = window->GetID(label);
    const ImVec2 label_size = CalcTextSize(label, NULL, true);
    const ImVec2 frame_size = CalcItemSize(size_arg, CalcItemWidth(), (is_multiline ? g.FontSize * 8.0f : label_size.y) + style.FramePadding.y * 2.0f);
    const ImRect frame_bb(window->DC.CursorPos, window->DC.CursorPos + frame_size);
    const ImRect total_bb(frame_bb.Min, frame_bb.Max + ImVec2(label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f, 0.0f));

    ImGuiWindow* draw_window = window;
    ImVec2 inner_size = frame_size;
    ImGuiLastItemData item;
    if (is_multiline)
    {
        // many lines are in a window of their own, for its scrollbar
        const ImVec2 pos = window->DC.CursorPos;
        ItemSize(total_bb, style.FramePadding.y);
        if (!ItemAdd(total_bb, id, &frame_bb, ImGuiItemFlags_Inputable))
        {
            EndGroup();
            return false;
        }
        item = g.LastItemData;
        window->DC.CursorPos = pos;

        // Tab goes past a field that takes tabs
        const bool by_enter = IsKeyPressed(ImGuiKey_Enter, false) || IsKeyPressed(ImGuiKey_KeypadEnter, false);
        if (g.NavActivateId == id && g.NavActivateIsTyping && !by_enter && (flags & ImGuiInputTextFlags_AllowTabInput))
            g.NavActivateId = 0;
        const ImGuiID activate = g.NavActivateId;
        if (g.ActiveId == id)
            g.NavActivateId = 0;                 // Enter is for the text, not to go into the window
        PushStyleColor(ImGuiCol_ChildBg, style.Colors[ImGuiCol_FrameBg]);
        PushStyleVar(ImGuiStyleVar_ChildRounding, style.FrameRounding);
        PushStyleVar(ImGuiStyleVar_ChildBorderSize, style.FrameBorderSize);
        PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        const bool visible = BeginChildEx(label, id, frame_bb.GetSize(), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoMove);
        g.NavActivateId = activate;
        PopStyleVar(3);
        PopStyleColor();
        if (!visible)
        {
            EndChild();
            EndGroup();
            return false;
        }
        draw_window = g.CurrentWindow;
        draw_window->DC.HasNavItems = true;
        draw_window->DC.CursorPos += style.FramePadding;
        inner_size.x -= draw_window->ScrollbarSizes.x;
        g.LastItemData = item;
    }
    else
    {
        ItemSize(total_bb, style.FramePadding.y);
        if (!(flags & ImGuiInputTextFlags_MergedItem) && !ItemAdd(total_bb, id, &frame_bb, ImGuiItemFlags_Inputable))
            return false;
    }

    bool hovered = ItemHoverable(frame_bb, id, g.LastItemData.ItemFlags | ImGuiItemFlags_NoNavDisableMouseHover);
    if (hovered)
        SetMouseCursor(ImGuiMouseCursor_TextInput);
    if (g.NavDisableMouseHover)
        hovered = false;

    if (g.LastItemData.ItemFlags & ImGuiItemFlags_ReadOnly)
        flags |= ImGuiInputTextFlags_ReadOnly;
    const bool is_readonly = (flags & ImGuiInputTextFlags_ReadOnly) != 0;
    const bool is_password = (flags & ImGuiInputTextFlags_Password) != 0;
    const bool is_undoable = (flags & ImGuiInputTextFlags_NoUndoRedo) == 0;

    //--- begin to type, or not any more
    State* s = g.InputTextState && g.InputTextState->ID == id ? g.InputTextState : NULL;
    const ImGuiID bar_id = is_multiline ? GetWindowScrollbarID(draw_window, ImGuiAxis_Y) : 0;
    const bool by_keyboard = g.ActiveId != id && g.NavActivateId == id && (g.NavActivateIsTyping || g.NavInputSource == ImGuiInputSource_Keyboard);
    const bool clicked = hovered && io.MouseClicked[0];
    const bool scrolling = is_multiline && s && g.ActiveId == bar_id;
    const bool scrolled = is_multiline && s && g.ActiveId == 0 && g.ActiveIdPreviousFrame == bar_id;
    const bool become_active = clicked || scrolled || by_keyboard;
    bool select_all = false, clear_active_id = false;

    if (((become_active || scrolling) && g.ActiveId != id) || (s && s->SingleLine == is_multiline))
    {
        if (!g.InputTextState)
            g.InputTextState = IM_NEW<State>();
        s = g.InputTextState;
        const int len = (int)strlen(buf);
        const bool same = s->ID == id && s->SingleLine == !is_multiline && s->Len == len && s->Text.Size > len && memcmp(s->Text.Data, buf, (size_t)len) == 0;
        if (s->Held)
        {
            s->LeftId = (s->Flags & ImGuiInputTextFlags_ReadOnly) ? 0 : s->ID;
            s->LeftText.swap(s->Text);
            s->Held = false;
        }
        s->Before.resize(len + 1);
        memcpy(s->Before.Data, buf, (size_t)len + 1);
        if (!is_readonly)
        {
            s->Text.resize(ImMax(buf_size, len + 1) + 1);
            memcpy(s->Text.Data, buf, (size_t)len + 1);
        }
        s->ID = id;
        s->Len = len;
        s->SingleLine = !is_multiline;
        s->Blink = -0.30f;
        s->Scroll = ImVec2(0.0f, 0.0f);
        if (flags & ImGuiInputTextFlags_ElideLeft)
            s->Scroll.x = ImMax(0.0f, CalcTextSize(buf).x - frame_size.x + style.FramePadding.x * 2.0f);
        if (same)
            s->clamp();
        else
        {
            s->forget_from(0);
            s->Caret = s->From = s->To = 0;
            s->WantedX = -1.0f;
            s->KeepAllSelected = false;
        }
        if (!is_multiline)
        {
            const bool by_tab = g.NavActivateIsTyping && !IsKeyPressed(ImGuiKey_Enter, false) && !IsKeyPressed(ImGuiKey_KeypadEnter, false);
            select_all = (flags & ImGuiInputTextFlags_AutoSelectAll) || (by_keyboard && !(same && by_tab)) || (clicked && io.KeyCtrl);
        }
    }

    if (g.ActiveId != id && become_active)
    {
        SetActiveID(id, window);
        SetNavID(id, window);
        FocusWindow(window);
    }
    else if (g.ActiveId == id && io.MouseClicked[0] && !become_active)
        clear_active_id = true;                  // somewhere else

    if (g.ActiveId == id && !s)
        ClearActiveID();
    const bool is_active = g.ActiveId == id;
    if (s)
    {
        s->Flags = flags;
        if (is_readonly)
            s->Len = (int)strlen(buf);
        s->Src = is_readonly ? buf : s->Text.Data;
        s->clamp();
    }
    if (is_active)
    {
        s->Held = true;
        // these keys do not move the keyboard to another item
        g.ActiveIdUsesArrows = true;
        for (ImGuiKey key : { ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Delete, ImGuiKey_Backspace, ImGuiKey_Home, ImGuiKey_End, ImGuiKey_Escape })
            SetKeyOwner(key, id);
        if (is_multiline || (flags & ImGuiInputTextFlags_CallbackHistory))
            for (ImGuiKey key : { ImGuiKey_UpArrow, ImGuiKey_DownArrow })
                SetKeyOwner(key, id);
        if (is_multiline)
            for (ImGuiKey key : { ImGuiKey_PageUp, ImGuiKey_PageDown })
                SetKeyOwner(key, id);
        if (((flags & ImGuiInputTextFlags_AllowTabInput) && !is_readonly) || (flags & ImGuiInputTextFlags_CallbackCompletion))
            SetKeyOwner(ImGuiKey_Tab, id);
        if (clicked)
            SetKeyOwner(ImGuiKey_MouseLeft, id);
    }

    bool render_caret = is_active || (s && scrolling);
    bool value_changed = false, validated = false, revert = false;
    float scroll_y = is_multiline ? draw_window->Scroll.y : 0.0f;

    // from here on all sizes are of stars
    const bool from_state = render_caret && !is_readonly;
    const bool showing_hint = hint && (from_state ? s->Text.Data : buf)[0] == 0;
    if (is_password && !showing_hint)
    {
        ImFont* stars = &g.InputTextPasswordFont;
        stars->FontSize = g.Font->FontSize;
        stars->Scale = g.Font->Scale;
        stars->Ascent = g.Font->Ascent;
        stars->Descent = g.Font->Descent;
        stars->ContainerAtlas = g.Font->ContainerAtlas;
        stars->Only = '*';
        stars->OnlyFrom = g.Font;
        PushFont(stars);
    }

    //--- the mouse, letters
    if (is_active)
    {
        s->Edited = false;
        s->Capacity = buf_size;
        g.ActiveIdAllowOverlap = !io.MouseDown[0];
        const ImVec2 mouse(io.MousePos.x - frame_bb.Min.x - style.FramePadding.x + s->Scroll.x, is_multiline ? io.MousePos.y - draw_window->DC.CursorPos.y : 0.0f);
        edit_with_mouse(s, mouse, hovered, select_all);

        if ((flags & ImGuiInputTextFlags_AllowTabInput) && !is_readonly && IsKeyChordPressed(ImGuiKey_Tab, true))
        {
            unsigned int c = '\t';
            if (accept_character(c, flags, callback, user_data))
                s->type(c);
        }
        // Ctrl with a key is no letter, Alt Gr is Ctrl with Alt
        const bool is_shortcut = io.KeyCtrl && (!io.KeyAlt || io.ConfigMacOSXBehaviors);
        if (!is_shortcut && !is_readonly && !by_keyboard)
            for (ImWchar typed : io.InputQueueCharacters)
            {
                unsigned int c = typed;
                if (c != '\t' && accept_character(c, flags, callback, user_data))
                    s->type(c);
            }
        io.InputQueueCharacters.resize(0);
    }

    //--- keys
    if (is_active && !g.ActiveIdIsJustActivated && !clear_active_id)
    {
        const bool can_copy = !is_password && (!is_multiline || s->selected());
        const bool cut = (IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_X, true) || IsKeyChordPressed(ImGuiMod_Shift | ImGuiKey_Delete, true)) && !is_readonly && can_copy;
        const bool copy = (IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_C) || IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Insert)) && can_copy;
        const int page_lines = ImMax((int)((inner_size.y - style.FramePadding.y) / g.FontSize), 1);
        const bool enter = IsKeyPressed(ImGuiKey_Enter, true) || IsKeyPressed(ImGuiKey_KeypadEnter, true);

        if (cut || copy)
        {
            copy_selected(s);
            if (cut)
            {
                if (!s->selected())
                    s->select_all();
                s->remove_selected();
                s->Follow = true;
            }
        }
        else if (edit_with_keys(s, draw_window, page_lines, is_readonly, scroll_y))
        {
        }
        else if (enter)
        {
            const bool ctrl_is_new_line = (flags & ImGuiInputTextFlags_CtrlEnterForNewLine) != 0;
            unsigned int c = '\n';
            if (!is_multiline || ctrl_is_new_line != io.KeyCtrl)
            {
                validated = true;
                if (io.ConfigInputTextEnterKeepActive && !is_multiline)
                    s->select_all();
                else
                    clear_active_id = true;
            }
            else if (!is_readonly && accept_character(c, flags, callback, user_data))
                s->type(c);
        }
        else if (IsKeyChordPressed(ImGuiKey_Escape, true))
        {
            const bool clears = (flags & ImGuiInputTextFlags_EscapeClearsAll) != 0;
            revert = !clears || buf[0] != 0;
            if (!clears || buf[0] == 0)
            {
                clear_active_id = true;
                render_caret = false;
            }
        }
        else if (IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_V, true) || IsKeyChordPressed(ImGuiMod_Shift | ImGuiKey_Insert, true))
        {
            if (!is_readonly)
                paste(s, flags, callback, user_data);
        }
        else if (IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_A))
        {
            s->select_all();
            s->Follow = true;
        }
        else if (!is_readonly && is_undoable)
        {
            const bool undo = IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z, true);
            const bool redo = IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y, true) || (io.ConfigMacOSXBehaviors && IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z, true));
            if (undo || redo)
            {
                undo ? s->undo() : s->redo();
                s->wake();
            }
        }
    }

    //--- what was typed goes to the program
    const char* new_text = NULL;
    int new_len = 0;
    if (is_active)
    {
        if (revert && !is_readonly)
        {
            const char* to = (flags & ImGuiInputTextFlags_EscapeClearsAll) ? "" : s->Before.Data;
            if (strcmp(s->Text.Data, to) != 0)
                s->replace(0, s->Len, to, (int)strlen(to));
        }
        if (flags & (ImGuiInputTextFlags_CallbackCompletion | ImGuiInputTextFlags_CallbackHistory | ImGuiInputTextFlags_CallbackEdit | ImGuiInputTextFlags_CallbackAlways))
            tell_program(s, buf, is_readonly, flags, callback, user_data);
        if (!is_readonly && strcmp(s->Text.Data, buf) != 0)
        {
            new_text = s->Text.Data;
            new_len = s->Len;
        }
    }
    else if (g.InputTextState)
    {
        // left since the last frame. A field made anew each frame from a value has forgotten what was typed
        State* old = g.InputTextState;
        const bool just_left = old->ID == id && old->Held;
        if (just_left)
            old->Held = false;
        const char* text = just_left ? old->Text.Data : old->LeftId == id ? old->LeftText.Data : NULL;
        if (text && !is_readonly && g.DeactivatedId == id && g.DeactivatedWasEdited && strcmp(text, buf) != 0)
        {
            new_text = text;
            new_len = (int)strlen(text);
        }
        if (old->LeftId == id)
            old->LeftId = 0;
    }
    if (new_text)
    {
        value_changed = true;
        if (flags & ImGuiInputTextFlags_CallbackResize)
        {
            ImGuiInputTextCallbackData d;
            d.Ctx = &g;
            d.EventFlag = ImGuiInputTextFlags_CallbackResize;
            d.Flags = flags;
            d.UserData = user_data;
            d.Buf = buf;
            d.BufTextLen = new_len;
            d.BufSize = ImMax(buf_size, new_len + 1);
            callback(&d);
            buf = d.Buf;
            buf_size = d.BufSize;
            new_len = ImMin(d.BufTextLen, buf_size - 1);
        }
        ImStrncpy(buf, new_text, (size_t)ImMin(new_len + 1, buf_size));
    }
    if (g.ActiveId == id)
    {
        if (clear_active_id)
            ClearActiveID();
        else
            io.WantTextInput = true;
    }

    //--- draw
    if (!is_multiline)
    {
        RenderNavCursor(frame_bb, id);
        draw_field(draw_window, frame_bb, id);
    }
    const ImVec4 clip(frame_bb.Min.x, frame_bb.Min.y, frame_bb.Min.x + inner_size.x, frame_bb.Min.y + inner_size.y);
    ImVec2 draw_pos = is_multiline ? draw_window->DC.CursorPos : frame_bb.Min + style.FramePadding;
    const char* text = from_state ? s->Text.Data : buf;
    const char* text_end = render_caret ? text + s->Len : text + strlen(text);
    float text_height = 0.0f;
    ImDrawList* list = draw_window->DrawList;

    if (is_multiline)
    {
        int lines = 1;
        for (const char* p = text; (p = (const char*)memchr(p, '\n', (size_t)(text_end - p))) != NULL; p++)
            lines++;
        text_height = lines * g.FontSize;
    }

    // the bottom left of a place in the text, from draw_pos
    auto place = [&](int i)
    {
        const int a = s->line_begin(i);
        int line = 1;
        if (is_multiline)
            for (const char* p = text; (p = (const char*)memchr(p, '\n', (size_t)(text + a - p))) != NULL; p++)
                line++;
        return ImVec2(State::width(text + a, text + i), line * g.FontSize);
    };
    ImVec2 caret;
    if (render_caret)
    {
        s->Src = text;
        caret = place(s->Caret);
        if (s->Follow)
        {
            if (!(flags & ImGuiInputTextFlags_NoHorizontalScroll))
            {
                const float step = inner_size.x * 0.25f, visible = inner_size.x - style.FramePadding.x;
                if (caret.x < s->Scroll.x)
                    s->Scroll.x = IM_TRUNC(ImMax(0.0f, caret.x - step));
                else if (caret.x - visible >= s->Scroll.x)
                    s->Scroll.x = IM_TRUNC(caret.x - visible + step);
            }
            if (is_multiline)
            {
                const float visible = inner_size.y - style.FramePadding.y * 2.0f;
                if (caret.y - g.FontSize < scroll_y)
                    scroll_y = ImMax(0.0f, caret.y - g.FontSize);
                else if (caret.y - visible >= scroll_y)
                    scroll_y = caret.y - visible;
                scroll_y = ImClamp(scroll_y, 0.0f, ImMax(text_height - visible, 0.0f));
                draw_pos.y += draw_window->Scroll.y - scroll_y;
                draw_window->Scroll.y = scroll_y;
            }
            s->Follow = false;
        }
        draw_pos.x -= s->Scroll.x;

        if (s->selected())
        {
            const ImU32 col = GetColorU32(ImGuiCol_TextSelectedBg);
            const float up = is_multiline ? 0.0f : -1.0f, down = is_multiline ? 0.0f : 2.0f;
            const float blank = IM_TRUNC(g.Font->GetCharAdvance(' ') * 0.50f);       // an empty line
            ImVec2 at = draw_pos + place(s->first());
            for (int i = s->first(); i < s->last() && at.y <= clip.w + g.FontSize; at = ImVec2(draw_pos.x, at.y + g.FontSize))
            {
                const int e = ImMin(s->line_end(i), s->last());
                if (at.y >= clip.y)
                {
                    float w = State::width(text + i, text + e);
                    if (w <= 0.0f)
                        w = blank;
                    ImRect r(at.x, at.y + up - g.FontSize, at.x + w, at.y + down);
                    r.ClipWith(clip);
                    if (r.Overlaps(clip))
                        list->AddRectFilled(r.Min, r.Max, col);
                }
                i = e + 1;
            }
        }
    }
    else if (flags & ImGuiInputTextFlags_ElideLeft)
        draw_pos.x = ImMin(draw_pos.x, frame_bb.Max.x - CalcTextSize(showing_hint ? hint : text).x - style.FramePadding.x);

    if (showing_hint)
    {
        text = hint;
        text_end = hint + strlen(hint);
    }
    if (is_multiline || text_end - text < 2 * 1024 * 1024)
    {
        PushTextOutlineOff();
        list->AddText(g.Font, g.FontSize, draw_pos, GetColorU32(showing_hint ? ImGuiCol_TextDisabled : ImGuiCol_Text), text, text_end, 0.0f, is_multiline ? NULL : &clip);
        PopTextOutlineOff();
    }

    if (render_caret)
    {
        s->Blink += io.DeltaTime;
        const bool visible = !io.ConfigInputTextCursorBlink || s->Blink <= 0.0f || ImFmod(s->Blink, 1.20f) <= 0.80f;
        const ImVec2 at = ImTrunc(draw_pos + caret);
        const ImRect r(at.x, at.y - g.FontSize + 0.5f, at.x + 1.0f, at.y - 1.5f);
        if (visible && r.Overlaps(clip))
            list->AddLine(r.Min, r.GetBL(), GetColorU32(ImGuiCol_Text));
        if (!is_readonly)
        {
            g.PlatformImeData.WantVisible = true;
            g.PlatformImeData.InputPos = ImVec2(at.x - 1.0f, at.y - g.FontSize);
            g.PlatformImeData.InputLineHeight = g.FontSize;
        }
    }

    if (is_password && !showing_hint)
        PopFont();

    if (is_multiline)
    {
        Dummy(ImVec2(inner_size.x, text_height + style.FramePadding.y));
        PushItemFlag(ImGuiItemFlags_NoNav | ImGuiItemFlags_NoTabStop | ImGuiItemFlags_AllowDuplicateId, true);
        EndChild();
        PopItemFlag();
        item.StatusFlags |= g.LastItemData.StatusFlags & ImGuiItemStatusFlags_HoveredWindow;
        EndGroup();
        // the group is the item, unless its scrollbar is used
        if (g.LastItemData.ID == 0 || g.LastItemData.ID != bar_id)
        {
            g.LastItemData.ID = id;
            g.LastItemData.ItemFlags = item.ItemFlags;
            g.LastItemData.StatusFlags = item.StatusFlags;
        }
    }
    if (s)
        s->Src = NULL;

    if (label_size.x > 0.0f)
        RenderText(ImVec2(frame_bb.Max.x + style.ItemInnerSpacing.x, frame_bb.Min.y + style.FramePadding.y), label);
    if (value_changed)
        MarkItemEdited(id);
    GTestInfo(id, label);
    return (flags & ImGuiInputTextFlags_EnterReturnsTrue) ? validated : value_changed;
}

bool ImGui::InputText(const char* label, char* buf, size_t buf_size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
    return InputTextEx(label, NULL, buf, (int)buf_size, ImVec2(0, 0), flags, callback, user_data);
}

bool ImGui::InputTextMultiline(const char* label, char* buf, size_t buf_size, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
    return InputTextEx(label, NULL, buf, (int)buf_size, size, flags | ImGuiInputTextFlags_Multiline, callback, user_data);
}

void ImGui::EditShutdown()
{
    IM_DELETE(GImGui->InputTextState);
    GImGui->InputTextState = NULL;
}

//------------------------------------------------------- numbers

bool ImGui::InputScalar(const char* label, ImGuiDataType type, void* v, const void* step, const void* step_fast, const char* format, ImGuiInputTextFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    ImGuiStyle& style = g.Style;
    if (!format)
        format = DataTypeGetInfo(type)->PrintFmt;

    ImU64 zero = 0;
    char buf[64];
    if ((flags & ImGuiInputTextFlags_DisplayEmptyRefVal) && DataTypeCompare(type, v, &zero) == 0)
        buf[0] = 0;
    else
        DataTypeFormatString(buf, IM_ARRAYSIZE(buf), type, v, format);
    flags |= ImGuiInputTextFlags_AutoSelectAll | (ImGuiInputTextFlags)ImGuiInputTextFlags_LocalizeDecimalPoint;

    // edited is only said of another value, not of another text
    auto field = [&](const char* name)
    {
        PushItemFlag(ImGuiItemFlags_NoMarkEdited, true);
        const bool typed = InputText(name, buf, IM_ARRAYSIZE(buf), flags);
        PopItemFlag();
        return typed && DataTypeApplyFromText(buf, type, v, format, (flags & ImGuiInputTextFlags_ParseEmptyRefVal) ? &zero : NULL);
    };

    bool changed = false;
    if (!step)
        changed = field(label);
    else
    {
        const float size = GetFrameHeight();
        BeginGroup();
        PushID(label);
        SetNextItemWidth(ImMax(1.0f, CalcItemWidth() - (size + style.ItemInnerSpacing.x) * 2));
        changed = field("");

        const ImVec2 padding = style.FramePadding;
        style.FramePadding.x = style.FramePadding.y;
        const bool is_readonly = (flags & ImGuiInputTextFlags_ReadOnly) != 0;
        if (is_readonly)
            BeginDisabled();
        PushItemFlag(ImGuiItemFlags_ButtonRepeat, true);
        for (const char* op : { "-", "+" })
        {
            SameLine(0, style.ItemInnerSpacing.x);
            if (ButtonEx(op, ImVec2(size, size)))
            {
                DataTypeApplyOp(type, op[0], v, v, g.IO.KeyCtrl && step_fast ? step_fast : step);
                changed = true;
            }
        }
        PopItemFlag();
        if (is_readonly)
            EndDisabled();

        const char* label_end = FindRenderedTextEnd(label);
        if (label != label_end)
        {
            SameLine(0, style.ItemInnerSpacing.x);
            TextEx(label, label_end);
        }
        style.FramePadding = padding;
        PopID();
        EndGroup();
    }
    g.LastItemData.ItemFlags &= ~ImGuiItemFlags_NoMarkEdited;
    if (changed)
        MarkItemEdited(g.LastItemData.ID);
    return changed;
}

bool ImGui::InputScalarN(const char* label, ImGuiDataType type, void* v, int components, const void* step, const void* step_fast, const char* format, ImGuiInputTextFlags flags)
{
    ImGuiWindow* window = GetCurrentWindow();
    if (window->SkipItems)
        return false;
    ImGuiContext& g = *GImGui;
    bool changed = false;
    BeginGroup();
    PushID(label);
    PushMultiItemsWidths(components, CalcItemWidth());
    for (int i = 0; i < components; i++)
    {
        PushID(i);
        if (i > 0)
            SameLine(0, g.Style.ItemInnerSpacing.x);
        changed |= InputScalar("", type, (char*)v + i * DataTypeGetInfo(type)->Size, step, step_fast, format, flags);
        PopID();
        PopItemWidth();
    }
    PopID();
    const char* label_end = FindRenderedTextEnd(label);
    if (label != label_end)
    {
        SameLine(0.0f, g.Style.ItemInnerSpacing.x);
        TextEx(label, label_end);
    }
    EndGroup();
    return changed;
}

bool ImGui::InputFloat(const char* label, float* v, float step, float step_fast, const char* format, ImGuiInputTextFlags flags)
{
    return InputScalar(label, ImGuiDataType_Float, v, step > 0.0f ? &step : NULL, step_fast > 0.0f ? &step_fast : NULL, format, flags);
}
bool ImGui::InputFloat2(const char* label, float v[2], const char* format, ImGuiInputTextFlags flags) { return InputScalarN(label, ImGuiDataType_Float, v, 2, NULL, NULL, format, flags); }
bool ImGui::InputFloat3(const char* label, float v[3], const char* format, ImGuiInputTextFlags flags) { return InputScalarN(label, ImGuiDataType_Float, v, 3, NULL, NULL, format, flags); }
bool ImGui::InputFloat4(const char* label, float v[4], const char* format, ImGuiInputTextFlags flags) { return InputScalarN(label, ImGuiDataType_Float, v, 4, NULL, NULL, format, flags); }

bool ImGui::InputInt(const char* label, int* v, int step, int step_fast, ImGuiInputTextFlags flags)
{
    const char* format = (flags & ImGuiInputTextFlags_CharsHexadecimal) ? "%08X" : "%d";
    return InputScalar(label, ImGuiDataType_S32, v, step > 0 ? &step : NULL, step_fast > 0 ? &step_fast : NULL, format, flags);
}
bool ImGui::InputInt2(const char* label, int v[2], ImGuiInputTextFlags flags) { return InputScalarN(label, ImGuiDataType_S32, v, 2, NULL, NULL, "%d", flags); }
bool ImGui::InputInt3(const char* label, int v[3], ImGuiInputTextFlags flags) { return InputScalarN(label, ImGuiDataType_S32, v, 3, NULL, NULL, "%d", flags); }
bool ImGui::InputInt4(const char* label, int v[4], ImGuiInputTextFlags flags) { return InputScalarN(label, ImGuiDataType_S32, v, 4, NULL, NULL, "%d", flags); }

// "Speed: %.2f m/s" is typed in as "%.2f"
static void only_the_number(char* out, size_t size, const char* format)
{
    while (format[0] && !(format[0] == '%' && format[1] != '%'))
        format += format[0] == '%' ? 2 : 1;
    const char* end = format;
    if (*end)
        for (end++; *end; end++)
        {
            const char c = *end;
            const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            if (letter && !strchr("hjltwzIL", c))
            {
                end++;
                break;
            }
        }
    ImStrncpy(out, format, ImMin((size_t)(end - format) + 1, size));
}

bool ImGui::TempInputScalar(const ImRect& bb, ImGuiID id, const char* label, ImGuiDataType type, void* v, const char* format, const void* min, const void* max)
{
    ImGuiContext& g = *GImGui;
    const ImGuiDataTypeInfo* info = DataTypeGetInfo(type);
    char number[32], buf[32];
    only_the_number(number, sizeof(number), format);
    if (number[0] == 0)
        ImStrncpy(number, info->PrintFmt, sizeof(number));
    DataTypeFormatString(buf, sizeof(buf), type, v, number);
    char* a = buf;
    while (ImCharIsBlankA(*a))
        a++;
    char* e = a + strlen(a);
    while (e > a && ImCharIsBlankA(e[-1]))
        e--;
    *e = 0;
    memmove(buf, a, (size_t)(e - a) + 1);

    // the field takes the slider's place and id
    const bool begins = g.TempInputId != id;
    if (begins)
        ClearActiveID();
    g.CurrentWindow->DC.CursorPos = bb.Min;
    g.LastItemData.ItemFlags |= ImGuiItemFlags_NoMarkEdited | ImGuiItemFlags_AllowDuplicateId;
    const bool typed = InputTextEx(label, NULL, buf, sizeof(buf), bb.GetSize(), ImGuiInputTextFlags_AutoSelectAll | (ImGuiInputTextFlags)ImGuiInputTextFlags_LocalizeDecimalPoint | (ImGuiInputTextFlags)ImGuiInputTextFlags_MergedItem);
    if (begins)
        g.TempInputId = g.ActiveId;
    g.LastItemData.ItemFlags &= ~ImGuiItemFlags_NoMarkEdited;
    if (!typed)
        return false;

    ImU64 was = 0;
    memcpy(&was, v, info->Size);
    DataTypeApplyFromText(buf, type, v, number);
    if (min || max)
    {
        if (min && max && DataTypeCompare(type, min, max) > 0)
            ImSwap(min, max);
        DataTypeClamp(type, v, min, max);
    }
    if (memcmp(&was, v, info->Size) == 0)
        return false;
    MarkItemEdited(id);
    return true;
}

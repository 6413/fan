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
#define GLFW_INCLUDE_NONE
#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <GLFW/glfw3.h>
  #define GLFW_EXPOSE_NATIVE_WIN32
  #include <GLFW/glfw3native.h>
#else
  #include <GLFW/glfw3.h>
#endif

module fan.graphics.gui.core;

#if defined(FAN_TEST)       // the keys a test holds
extern "C++" int fan_test_get_key(GLFWwindow* window, int key);
#define glfwGetKey fan_test_get_key
#endif

static struct GlfwState
{
    GLFWwindow* Window;
    double      Time;
    bool        MouseInside;
    ImVec2      LastMousePos;
    GLFWcursor* Cursors[ImGuiMouseCursor_COUNT];
    int         CursorShown;        // -1: hidden, -2: not known
    GLFWwindowfocusfun Focus;       // set by others before
    GLFWcursorposfun   CursorPos;
    GLFWcursorenterfun CursorEnter;
    GLFWmousebuttonfun MouseButton;
    GLFWscrollfun      Scroll;
    GLFWkeyfun         Key;
    GLFWcharfun        Char;
#if defined(_WIN32)
    WNDPROC     WindowProc;
#endif
} s;

static ImGuiKey to_gui_key(int key)
{
    if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9) return (ImGuiKey)(ImGuiKey_0 + (key - GLFW_KEY_0));
    if (key >= GLFW_KEY_A && key <= GLFW_KEY_Z) return (ImGuiKey)(ImGuiKey_A + (key - GLFW_KEY_A));
    if (key >= GLFW_KEY_F1 && key <= GLFW_KEY_F24) return (ImGuiKey)(ImGuiKey_F1 + (key - GLFW_KEY_F1));
    if (key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_9) return (ImGuiKey)(ImGuiKey_Keypad0 + (key - GLFW_KEY_KP_0));
    switch (key)
    {
    case GLFW_KEY_TAB: return ImGuiKey_Tab;
    case GLFW_KEY_LEFT: return ImGuiKey_LeftArrow;
    case GLFW_KEY_RIGHT: return ImGuiKey_RightArrow;
    case GLFW_KEY_UP: return ImGuiKey_UpArrow;
    case GLFW_KEY_DOWN: return ImGuiKey_DownArrow;
    case GLFW_KEY_PAGE_UP: return ImGuiKey_PageUp;
    case GLFW_KEY_PAGE_DOWN: return ImGuiKey_PageDown;
    case GLFW_KEY_HOME: return ImGuiKey_Home;
    case GLFW_KEY_END: return ImGuiKey_End;
    case GLFW_KEY_INSERT: return ImGuiKey_Insert;
    case GLFW_KEY_DELETE: return ImGuiKey_Delete;
    case GLFW_KEY_BACKSPACE: return ImGuiKey_Backspace;
    case GLFW_KEY_SPACE: return ImGuiKey_Space;
    case GLFW_KEY_ENTER: return ImGuiKey_Enter;
    case GLFW_KEY_ESCAPE: return ImGuiKey_Escape;
    case GLFW_KEY_APOSTROPHE: return ImGuiKey_Apostrophe;
    case GLFW_KEY_COMMA: return ImGuiKey_Comma;
    case GLFW_KEY_MINUS: return ImGuiKey_Minus;
    case GLFW_KEY_PERIOD: return ImGuiKey_Period;
    case GLFW_KEY_SLASH: return ImGuiKey_Slash;
    case GLFW_KEY_SEMICOLON: return ImGuiKey_Semicolon;
    case GLFW_KEY_EQUAL: return ImGuiKey_Equal;
    case GLFW_KEY_LEFT_BRACKET: return ImGuiKey_LeftBracket;
    case GLFW_KEY_BACKSLASH: return ImGuiKey_Backslash;
    case GLFW_KEY_RIGHT_BRACKET: return ImGuiKey_RightBracket;
    case GLFW_KEY_GRAVE_ACCENT: return ImGuiKey_GraveAccent;
    case GLFW_KEY_CAPS_LOCK: return ImGuiKey_CapsLock;
    case GLFW_KEY_SCROLL_LOCK: return ImGuiKey_ScrollLock;
    case GLFW_KEY_NUM_LOCK: return ImGuiKey_NumLock;
    case GLFW_KEY_PRINT_SCREEN: return ImGuiKey_PrintScreen;
    case GLFW_KEY_PAUSE: return ImGuiKey_Pause;
    case GLFW_KEY_KP_DECIMAL: return ImGuiKey_KeypadDecimal;
    case GLFW_KEY_KP_DIVIDE: return ImGuiKey_KeypadDivide;
    case GLFW_KEY_KP_MULTIPLY: return ImGuiKey_KeypadMultiply;
    case GLFW_KEY_KP_SUBTRACT: return ImGuiKey_KeypadSubtract;
    case GLFW_KEY_KP_ADD: return ImGuiKey_KeypadAdd;
    case GLFW_KEY_KP_ENTER: return ImGuiKey_KeypadEnter;
    case GLFW_KEY_KP_EQUAL: return ImGuiKey_KeypadEqual;
    case GLFW_KEY_LEFT_SHIFT: return ImGuiKey_LeftShift;
    case GLFW_KEY_LEFT_CONTROL: return ImGuiKey_LeftCtrl;
    case GLFW_KEY_LEFT_ALT: return ImGuiKey_LeftAlt;
    case GLFW_KEY_LEFT_SUPER: return ImGuiKey_LeftSuper;
    case GLFW_KEY_RIGHT_SHIFT: return ImGuiKey_RightShift;
    case GLFW_KEY_RIGHT_CONTROL: return ImGuiKey_RightCtrl;
    case GLFW_KEY_RIGHT_ALT: return ImGuiKey_RightAlt;
    case GLFW_KEY_RIGHT_SUPER: return ImGuiKey_RightSuper;
    case GLFW_KEY_MENU: return ImGuiKey_Menu;
    }
    return ImGuiKey_None;
}

// GLFW tells the key's place on a US keyboard, shortcuts want the letter on it (Ctrl+Z on a German one)
static int key_by_letter(int key, int scancode)
{
#if !defined(__EMSCRIPTEN__)
    if (key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_EQUAL)
        return key;
    GLFWerrorfun was = glfwSetErrorCallback(NULL);
    const char* name = glfwGetKeyName(key, scancode);
    glfwSetErrorCallback(was);
    (void)glfwGetError(NULL);
    if (!name || !name[0] || name[1])
        return key;
    const char c = name[0];
    if (c >= 'a' && c <= 'z')
        return GLFW_KEY_A + (c - 'a');
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || strchr("`-=[]\\,;'./", c))       // the key's number is the letter's
        return c;
#endif
    (void)scancode;
    return key;
}

static void on_modifiers(GLFWwindow* w)
{
    ImGuiIO& io = ImGui::GetIO();
    auto down = [&](int a, int b) { return glfwGetKey(w, a) == GLFW_PRESS || glfwGetKey(w, b) == GLFW_PRESS; };
    io.AddKeyEvent(ImGuiMod_Ctrl, down(GLFW_KEY_LEFT_CONTROL, GLFW_KEY_RIGHT_CONTROL));
    io.AddKeyEvent(ImGuiMod_Shift, down(GLFW_KEY_LEFT_SHIFT, GLFW_KEY_RIGHT_SHIFT));
    io.AddKeyEvent(ImGuiMod_Alt, down(GLFW_KEY_LEFT_ALT, GLFW_KEY_RIGHT_ALT));
    io.AddKeyEvent(ImGuiMod_Super, down(GLFW_KEY_LEFT_SUPER, GLFW_KEY_RIGHT_SUPER));
}
static void on_button(GLFWwindow* w, int button, int action, int mods)
{
    if (s.MouseButton) s.MouseButton(w, button, action, mods);
    on_modifiers(w);
    ImGui::GetIO().AddMouseButtonEvent(button, action == GLFW_PRESS);
}
static void on_scroll(GLFWwindow* w, double x, double y)
{
    if (s.Scroll) s.Scroll(w, x, y);
    ImGui::GetIO().AddMouseWheelEvent((float)x, (float)y);
}
static void on_key(GLFWwindow* w, int key, int scancode, int action, int mods)
{
    if (s.Key) s.Key(w, key, scancode, action, mods);
    if (action != GLFW_PRESS && action != GLFW_RELEASE)
        return;
    on_modifiers(w);
    ImGui::GetIO().AddKeyEvent(to_gui_key(key_by_letter(key, scancode)), action == GLFW_PRESS);
}
static void on_char(GLFWwindow* w, unsigned int c)
{
    if (s.Char) s.Char(w, c);
    ImGui::GetIO().AddInputCharacter(c);
}
static void on_focus(GLFWwindow* w, int focused)
{
    if (s.Focus) s.Focus(w, focused);
    ImGui::GetIO().AddFocusEvent(focused != 0);
}
static void on_move(GLFWwindow* w, double x, double y)
{
    if (s.CursorPos) s.CursorPos(w, x, y);
    s.LastMousePos = ImVec2((float)x, (float)y);
    ImGui::GetIO().AddMousePosEvent((float)x, (float)y);
}
static void on_enter(GLFWwindow* w, int entered)
{
    if (s.CursorEnter) s.CursorEnter(w, entered);
    ImGuiIO& io = ImGui::GetIO();
    if (entered)
        io.AddMousePosEvent(s.LastMousePos.x, s.LastMousePos.y);
    else if (s.MouseInside)
    {
        s.LastMousePos = io.MousePos;
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    }
    s.MouseInside = entered != 0;
}

#if defined(_WIN32)
// GLFW does not tell a finger from a mouse
static LRESULT CALLBACK window_proc(HWND window, UINT msg, WPARAM w, LPARAM l)
{
    if ((msg >= WM_MOUSEMOVE && msg <= WM_MBUTTONDBLCLK) || (msg >= WM_XBUTTONDOWN && msg <= WM_XBUTTONDBLCLK) || msg == WM_NCMOUSEMOVE)
    {
        const LPARAM extra = ::GetMessageExtraInfo() & 0xFFFFFF80;
        ImGui::GetIO().AddMouseSourceEvent(extra == 0xFF515700 ? ImGuiMouseSource_Pen : extra == 0xFF515780 ? ImGuiMouseSource_TouchScreen : ImGuiMouseSource_Mouse);
    }
    return ::CallWindowProcW(s.WindowProc, window, msg, w, l);
}
#endif

void GuiGlfwInit(GLFWwindow* window)
{
    s = GlfwState();
    s.Window = window;
    s.CursorShown = -2;
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_HasMouseCursors | ImGuiBackendFlags_HasSetMousePos;
    ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
    platform.Platform_SetClipboardTextFn = [](ImGuiContext*, const char* text) { glfwSetClipboardString(NULL, text); };
    platform.Platform_GetClipboardTextFn = [](ImGuiContext*) { return glfwGetClipboardString(NULL); };

    static const struct { int Gui, Glfw; } cursors[] =
    {
        { ImGuiMouseCursor_Arrow, GLFW_ARROW_CURSOR }, { ImGuiMouseCursor_TextInput, GLFW_IBEAM_CURSOR }, { ImGuiMouseCursor_Hand, GLFW_HAND_CURSOR },
        { ImGuiMouseCursor_ResizeNS, GLFW_VRESIZE_CURSOR }, { ImGuiMouseCursor_ResizeEW, GLFW_HRESIZE_CURSOR },
#if defined(GLFW_RESIZE_NESW_CURSOR)
        { ImGuiMouseCursor_ResizeAll, GLFW_RESIZE_ALL_CURSOR }, { ImGuiMouseCursor_ResizeNESW, GLFW_RESIZE_NESW_CURSOR },
        { ImGuiMouseCursor_ResizeNWSE, GLFW_RESIZE_NWSE_CURSOR }, { ImGuiMouseCursor_NotAllowed, GLFW_NOT_ALLOWED_CURSOR },
#endif
    };
    GLFWerrorfun was = glfwSetErrorCallback(NULL);      // not every system has all of them
    for (auto& c : cursors)
        s.Cursors[c.Gui] = glfwCreateStandardCursor(c.Glfw);
    glfwSetErrorCallback(was);
#if !defined(__EMSCRIPTEN__)
    (void)glfwGetError(NULL);
#endif

    s.Focus = glfwSetWindowFocusCallback(window, on_focus);
    s.CursorEnter = glfwSetCursorEnterCallback(window, on_enter);
    s.CursorPos = glfwSetCursorPosCallback(window, on_move);
    s.MouseButton = glfwSetMouseButtonCallback(window, on_button);
    s.Scroll = glfwSetScrollCallback(window, on_scroll);
    s.Key = glfwSetKeyCallback(window, on_key);
    s.Char = glfwSetCharCallback(window, on_char);

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    viewport->PlatformHandle = window;
#if defined(_WIN32)
    HWND handle = glfwGetWin32Window(window);
    viewport->PlatformHandleRaw = handle;
    s.WindowProc = (WNDPROC)::GetWindowLongPtrW(handle, GWLP_WNDPROC);
    ::SetWindowLongPtrW(handle, GWLP_WNDPROC, (LONG_PTR)window_proc);
#endif
}

void GuiGlfwShutdown()
{
    glfwSetWindowFocusCallback(s.Window, s.Focus);
    glfwSetCursorEnterCallback(s.Window, s.CursorEnter);
    glfwSetCursorPosCallback(s.Window, s.CursorPos);
    glfwSetMouseButtonCallback(s.Window, s.MouseButton);
    glfwSetScrollCallback(s.Window, s.Scroll);
    glfwSetKeyCallback(s.Window, s.Key);
    glfwSetCharCallback(s.Window, s.Char);
    for (GLFWcursor* cursor : s.Cursors)
        if (cursor)
            glfwDestroyCursor(cursor);
#if defined(_WIN32)
    ::SetWindowLongPtrW(glfwGetWin32Window(s.Window), GWLP_WNDPROC, (LONG_PTR)s.WindowProc);
#endif
    s = GlfwState();
}

void GuiGlfwNewFrame()
{
    ImGuiIO& io = ImGui::GetIO();
    int w, h, pixels_w, pixels_h;
    glfwGetWindowSize(s.Window, &w, &h);
    glfwGetFramebufferSize(s.Window, &pixels_w, &pixels_h);
    io.DisplaySize = ImVec2((float)w, (float)h);
    if (w > 0 && h > 0)
        io.DisplayFramebufferScale = ImVec2((float)pixels_w / w, (float)pixels_h / h);

    const double now = ImMax(glfwGetTime(), s.Time + 0.00001);
    io.DeltaTime = s.Time > 0.0 ? (float)(now - s.Time) : 1.0f / 60.0f;
    s.Time = now;

#if defined(__EMSCRIPTEN__)
    const bool focused = true;
#else
    const bool focused = glfwGetWindowAttrib(s.Window, GLFW_FOCUSED) != 0;
#endif
    if (focused && io.WantSetMousePos)
        glfwSetCursorPos(s.Window, io.MousePos.x, io.MousePos.y);
    io.WantSetMousePos = false;
    if (focused && !s.MouseInside)      // GLFW tells no moves then
    {
        double x, y;
        glfwGetCursorPos(s.Window, &x, &y);
        s.LastMousePos = ImVec2((float)x, (float)y);
        io.AddMousePosEvent((float)x, (float)y);
    }

    if ((io.ConfigFlags & ImGuiConfigFlags_NoMouseCursorChange) || glfwGetInputMode(s.Window, GLFW_CURSOR) == GLFW_CURSOR_DISABLED)
    {
        s.CursorShown = -2;
        return;
    }
    const ImGuiMouseCursor want = ImGui::GetMouseCursor();
    const int show = want == ImGuiMouseCursor_None || io.MouseDrawCursor ? -1 : want;
    if (show == s.CursorShown)
        return;
    s.CursorShown = show;
    if (show >= 0)
        glfwSetCursor(s.Window, s.Cursors[show] ? s.Cursors[show] : s.Cursors[ImGuiMouseCursor_Arrow]);
    glfwSetInputMode(s.Window, GLFW_CURSOR, show >= 0 ? GLFW_CURSOR_NORMAL : GLFW_CURSOR_HIDDEN);
}

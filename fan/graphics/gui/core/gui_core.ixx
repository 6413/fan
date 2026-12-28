// fan's gui core: windows, widgets, tables and docking as calls that are made each frame. The program uses it through
// gui:: (gui_base.ixx); the names here are the ones ImGui made common, so code written for it reads the same.
//   gui_core.cpp     frame, input, items, layout, settings file
//   gui_windows.cpp  windows, popups, scrolling, keyboard
//   gui_widgets.cpp  buttons, sliders, lists, menus, text     gui_color.cpp  colours
//   gui_edit.cpp     text fields                              gui_table.cpp  tables and columns
//   gui_tabs.cpp     tabs                                     gui_dock.cpp   docking
//   gui_draw.cpp     shapes and letters, drawn by gui_vulkan.cpp, in the browser by gui_wgpu.cpp
//   gui_glfw.cpp     input from the window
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
#ifndef GLFW_INCLUDE_NONE
  #define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>
#if defined(FAN_WASM)
  #include <webgpu/webgpu.h>
#endif

// printf's checks of the arguments
#if defined(__clang__) || defined(__GNUC__)
  #define IM_FMTARGS(f) __attribute__((format(printf, f, f + 1)))
  #define IM_FMTLIST(f) __attribute__((format(printf, f, 0)))
#else
  #define IM_FMTARGS(f)
  #define IM_FMTLIST(f)
#endif

export module fan.graphics.gui.core;

export {

typedef unsigned int ImGuiID;
typedef signed char ImS8;
typedef unsigned char ImU8;
typedef signed short ImS16;
typedef unsigned short ImU16;
typedef signed int ImS32;
typedef unsigned int ImU32;
typedef signed long long ImS64;
typedef unsigned long long ImU64;
typedef unsigned int ImWchar32;
typedef unsigned short ImWchar16;
typedef ImWchar32 ImWchar;
typedef ImU64 ImTextureID;
inline constexpr ImTextureID ImTextureID_Invalid = 0;
inline constexpr ImWchar IM_UNICODE_CODEPOINT_INVALID = 0xFFFD, IM_UNICODE_CODEPOINT_MAX = 0x10FFFF;

inline constexpr int IM_COL32_R_SHIFT = 0, IM_COL32_G_SHIFT = 8, IM_COL32_B_SHIFT = 16, IM_COL32_A_SHIFT = 24;
inline constexpr ImU32 IM_COL32_A_MASK = 0xFF000000;
constexpr ImU32 IM_COL32(int r, int g, int b, int a) { return ((ImU32)a << 24) | ((ImU32)b << 16) | ((ImU32)g << 8) | (ImU32)r; }
inline constexpr ImU32 IM_COL32_WHITE = 0xFFFFFFFF, IM_COL32_BLACK = 0xFF000000, IM_COL32_BLACK_TRANS = 0;
inline constexpr float IM_PI = 3.14159265358979323846f;
template <typename T, int N> constexpr int IM_ARRAYSIZE(const T (&)[N]) { return N; }

//======================================================= names
// The names of the options, keys and colours.

typedef int ImGuiCol;
typedef int ImGuiCond;
typedef int ImGuiDataType;
typedef int ImGuiMouseButton;
typedef int ImGuiMouseCursor;
typedef int ImGuiStyleVar;
typedef int ImGuiTableBgTarget;
typedef int ImGuiBackendFlags;
typedef int ImGuiButtonFlags;
typedef int ImGuiChildFlags;
typedef int ImGuiColorEditFlags;
typedef int ImGuiConfigFlags;
typedef int ImGuiComboFlags;
typedef int ImGuiDockNodeFlags;
typedef int ImGuiDragDropFlags;
typedef int ImGuiFocusedFlags;
typedef int ImGuiHoveredFlags;
typedef int ImGuiInputFlags;
typedef int ImGuiInputTextFlags;
typedef int ImGuiItemFlags;
typedef int ImGuiKeyChord;
typedef int ImGuiPopupFlags;
typedef int ImGuiMultiSelectFlags;
typedef int ImGuiSelectableFlags;
typedef int ImGuiSliderFlags;
typedef int ImGuiTabBarFlags;
typedef int ImGuiTabItemFlags;
typedef int ImGuiTableFlags;
typedef int ImGuiTableColumnFlags;
typedef int ImGuiTableRowFlags;
typedef int ImGuiTreeNodeFlags;
typedef int ImGuiViewportFlags;
typedef int ImGuiWindowFlags;
enum ImGuiDir : int;
enum ImGuiKey : int;
enum ImGuiMouseSource : int;
typedef int ImGuiDataAuthority;
typedef int ImGuiLayoutType;
typedef int ImGuiActivateFlags;
typedef int ImGuiDebugLogFlags;
typedef int ImGuiFocusRequestFlags;
typedef int ImGuiItemStatusFlags;
typedef int ImGuiOldColumnFlags;
typedef int ImGuiLogFlags;
typedef int ImGuiNavRenderCursorFlags;
typedef int ImGuiNavMoveFlags;
typedef int ImGuiNextItemDataFlags;
typedef int ImGuiNextWindowDataFlags;
typedef int ImGuiScrollFlags;
typedef int ImGuiSeparatorFlags;
typedef int ImGuiTextFlags;
typedef int ImGuiTooltipFlags;
typedef int ImGuiTypingSelectFlags;
typedef int ImGuiWindowRefreshFlags;
enum ImGuiWindowFlags_ {
    ImGuiWindowFlags_None = 0, ImGuiWindowFlags_NoTitleBar = 1 << 0, ImGuiWindowFlags_NoResize = 1 << 1,
    ImGuiWindowFlags_NoMove = 1 << 2, ImGuiWindowFlags_NoScrollbar = 1 << 3,
    ImGuiWindowFlags_NoScrollWithMouse = 1 << 4, ImGuiWindowFlags_NoCollapse = 1 << 5,
    ImGuiWindowFlags_AlwaysAutoResize = 1 << 6, ImGuiWindowFlags_NoBackground = 1 << 7,
    ImGuiWindowFlags_NoSavedSettings = 1 << 8, ImGuiWindowFlags_NoMouseInputs = 1 << 9,
    ImGuiWindowFlags_MenuBar = 1 << 10, ImGuiWindowFlags_HorizontalScrollbar = 1 << 11,
    ImGuiWindowFlags_NoFocusOnAppearing = 1 << 12, ImGuiWindowFlags_NoBringToFrontOnFocus = 1 << 13,
    ImGuiWindowFlags_AlwaysVerticalScrollbar= 1 << 14, ImGuiWindowFlags_AlwaysHorizontalScrollbar=1<< 15,
    ImGuiWindowFlags_NoNavInputs = 1 << 16, ImGuiWindowFlags_NoNavFocus = 1 << 17,
    ImGuiWindowFlags_UnsavedDocument = 1 << 18, ImGuiWindowFlags_NoDocking = 1 << 19,
    ImGuiWindowFlags_NoNav = ImGuiWindowFlags_NoNavInputs | ImGuiWindowFlags_NoNavFocus,
    ImGuiWindowFlags_NoDecoration = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoCollapse,
    ImGuiWindowFlags_NoInputs = ImGuiWindowFlags_NoMouseInputs | ImGuiWindowFlags_NoNavInputs | ImGuiWindowFlags_NoNavFocus,
    ImGuiWindowFlags_ChildWindow = 1 << 24, ImGuiWindowFlags_Tooltip = 1 << 25, ImGuiWindowFlags_Popup = 1 << 26,
    ImGuiWindowFlags_Modal = 1 << 27, ImGuiWindowFlags_ChildMenu = 1 << 28, ImGuiWindowFlags_DockNodeHost = 1 << 29,
};
enum ImGuiChildFlags_ {
    ImGuiChildFlags_None = 0, ImGuiChildFlags_Borders = 1 << 0, ImGuiChildFlags_AlwaysUseWindowPadding = 1 << 1,
    ImGuiChildFlags_ResizeX = 1 << 2, ImGuiChildFlags_ResizeY = 1 << 3, ImGuiChildFlags_AutoResizeX = 1 << 4,
    ImGuiChildFlags_AutoResizeY = 1 << 5, ImGuiChildFlags_AlwaysAutoResize = 1 << 6,
    ImGuiChildFlags_FrameStyle = 1 << 7, ImGuiChildFlags_NavFlattened = 1 << 8,
};
enum ImGuiItemFlags_ {
    ImGuiItemFlags_None = 0, ImGuiItemFlags_NoTabStop = 1 << 0, ImGuiItemFlags_NoNav = 1 << 1,
    ImGuiItemFlags_NoNavDefaultFocus = 1 << 2, ImGuiItemFlags_ButtonRepeat = 1 << 3,
    ImGuiItemFlags_AutoClosePopups = 1 << 4, ImGuiItemFlags_AllowDuplicateId = 1 << 5,
};
enum ImGuiInputTextFlags_ {
    ImGuiInputTextFlags_None = 0, ImGuiInputTextFlags_CharsDecimal = 1 << 0,
    ImGuiInputTextFlags_CharsHexadecimal = 1 << 1, ImGuiInputTextFlags_CharsScientific = 1 << 2,
    ImGuiInputTextFlags_CharsUppercase = 1 << 3, ImGuiInputTextFlags_CharsNoBlank = 1 << 4,
    ImGuiInputTextFlags_AllowTabInput = 1 << 5, ImGuiInputTextFlags_EnterReturnsTrue = 1 << 6,
    ImGuiInputTextFlags_EscapeClearsAll = 1 << 7, ImGuiInputTextFlags_CtrlEnterForNewLine = 1 << 8,
    ImGuiInputTextFlags_ReadOnly = 1 << 9, ImGuiInputTextFlags_Password = 1 << 10,
    ImGuiInputTextFlags_AlwaysOverwrite = 1 << 11, ImGuiInputTextFlags_AutoSelectAll = 1 << 12,
    ImGuiInputTextFlags_ParseEmptyRefVal = 1 << 13, ImGuiInputTextFlags_DisplayEmptyRefVal = 1 << 14,
    ImGuiInputTextFlags_NoHorizontalScroll = 1 << 15, ImGuiInputTextFlags_NoUndoRedo = 1 << 16,
    ImGuiInputTextFlags_ElideLeft = 1 << 17, ImGuiInputTextFlags_CallbackCompletion = 1 << 18,
    ImGuiInputTextFlags_CallbackHistory = 1 << 19, ImGuiInputTextFlags_CallbackAlways = 1 << 20,
    ImGuiInputTextFlags_CallbackCharFilter = 1 << 21, ImGuiInputTextFlags_CallbackResize = 1 << 22,
    ImGuiInputTextFlags_CallbackEdit = 1 << 23,
};
enum ImGuiTreeNodeFlags_ {
    ImGuiTreeNodeFlags_None = 0, ImGuiTreeNodeFlags_Selected = 1 << 0, ImGuiTreeNodeFlags_Framed = 1 << 1,
    ImGuiTreeNodeFlags_AllowOverlap = 1 << 2, ImGuiTreeNodeFlags_NoTreePushOnOpen = 1 << 3,
    ImGuiTreeNodeFlags_NoAutoOpenOnLog = 1 << 4, ImGuiTreeNodeFlags_DefaultOpen = 1 << 5,
    ImGuiTreeNodeFlags_OpenOnDoubleClick = 1 << 6, ImGuiTreeNodeFlags_OpenOnArrow = 1 << 7,
    ImGuiTreeNodeFlags_Leaf = 1 << 8, ImGuiTreeNodeFlags_Bullet = 1 << 9, ImGuiTreeNodeFlags_FramePadding = 1 << 10,
    ImGuiTreeNodeFlags_SpanAvailWidth = 1 << 11, ImGuiTreeNodeFlags_SpanFullWidth = 1 << 12,
    ImGuiTreeNodeFlags_SpanLabelWidth = 1 << 13, ImGuiTreeNodeFlags_SpanAllColumns = 1 << 14,
    ImGuiTreeNodeFlags_LabelSpanAllColumns = 1 << 15, ImGuiTreeNodeFlags_NavLeftJumpsBackHere = 1 << 17,
    ImGuiTreeNodeFlags_CollapsingHeader = ImGuiTreeNodeFlags_Framed | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_NoAutoOpenOnLog,
};
enum ImGuiPopupFlags_ {
    ImGuiPopupFlags_None = 0, ImGuiPopupFlags_MouseButtonLeft = 0, ImGuiPopupFlags_MouseButtonRight = 1,
    ImGuiPopupFlags_MouseButtonMiddle = 2, ImGuiPopupFlags_MouseButtonMask_ = 0x1F,
    ImGuiPopupFlags_MouseButtonDefault_ = 1, ImGuiPopupFlags_NoReopen = 1 << 5,
    ImGuiPopupFlags_NoOpenOverExistingPopup = 1 << 7, ImGuiPopupFlags_NoOpenOverItems = 1 << 8,
    ImGuiPopupFlags_AnyPopupId = 1 << 10, ImGuiPopupFlags_AnyPopupLevel = 1 << 11,
    ImGuiPopupFlags_AnyPopup = ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel,
};
enum ImGuiSelectableFlags_ {
    ImGuiSelectableFlags_None = 0, ImGuiSelectableFlags_NoAutoClosePopups = 1 << 0,
    ImGuiSelectableFlags_SpanAllColumns = 1 << 1, ImGuiSelectableFlags_AllowDoubleClick = 1 << 2,
    ImGuiSelectableFlags_Disabled = 1 << 3, ImGuiSelectableFlags_AllowOverlap = 1 << 4,
    ImGuiSelectableFlags_Highlight = 1 << 5,
};
enum ImGuiComboFlags_ {
    ImGuiComboFlags_None = 0, ImGuiComboFlags_PopupAlignLeft = 1 << 0, ImGuiComboFlags_HeightSmall = 1 << 1,
    ImGuiComboFlags_HeightRegular = 1 << 2, ImGuiComboFlags_HeightLarge = 1 << 3,
    ImGuiComboFlags_HeightLargest = 1 << 4, ImGuiComboFlags_NoArrowButton = 1 << 5,
    ImGuiComboFlags_NoPreview = 1 << 6, ImGuiComboFlags_WidthFitPreview = 1 << 7,
    ImGuiComboFlags_HeightMask_ = ImGuiComboFlags_HeightSmall | ImGuiComboFlags_HeightRegular | ImGuiComboFlags_HeightLarge | ImGuiComboFlags_HeightLargest,
};
enum ImGuiTabBarFlags_ {
    ImGuiTabBarFlags_None = 0, ImGuiTabBarFlags_Reorderable = 1 << 0, ImGuiTabBarFlags_AutoSelectNewTabs = 1 << 1,
    ImGuiTabBarFlags_TabListPopupButton = 1 << 2, ImGuiTabBarFlags_NoCloseWithMiddleMouseButton = 1 << 3,
    ImGuiTabBarFlags_NoTabListScrollingButtons = 1 << 4, ImGuiTabBarFlags_NoTooltip = 1 << 5,
    ImGuiTabBarFlags_DrawSelectedOverline = 1 << 6, ImGuiTabBarFlags_FittingPolicyResizeDown = 1 << 7,
    ImGuiTabBarFlags_FittingPolicyScroll = 1 << 8,
    ImGuiTabBarFlags_FittingPolicyMask_ = ImGuiTabBarFlags_FittingPolicyResizeDown | ImGuiTabBarFlags_FittingPolicyScroll,
    ImGuiTabBarFlags_FittingPolicyDefault_ = ImGuiTabBarFlags_FittingPolicyResizeDown,
};
enum ImGuiTabItemFlags_ {
    ImGuiTabItemFlags_None = 0, ImGuiTabItemFlags_UnsavedDocument = 1 << 0, ImGuiTabItemFlags_SetSelected = 1 << 1,
    ImGuiTabItemFlags_NoCloseWithMiddleMouseButton = 1 << 2, ImGuiTabItemFlags_NoPushId = 1 << 3,
    ImGuiTabItemFlags_NoTooltip = 1 << 4, ImGuiTabItemFlags_NoReorder = 1 << 5, ImGuiTabItemFlags_Leading = 1 << 6,
    ImGuiTabItemFlags_Trailing = 1 << 7, ImGuiTabItemFlags_NoAssumedClosure = 1 << 8,
};
enum ImGuiFocusedFlags_ {
    ImGuiFocusedFlags_None = 0, ImGuiFocusedFlags_ChildWindows = 1 << 0, ImGuiFocusedFlags_RootWindow = 1 << 1,
    ImGuiFocusedFlags_AnyWindow = 1 << 2, ImGuiFocusedFlags_NoPopupHierarchy = 1 << 3,
    ImGuiFocusedFlags_DockHierarchy = 1 << 4,
    ImGuiFocusedFlags_RootAndChildWindows = ImGuiFocusedFlags_RootWindow | ImGuiFocusedFlags_ChildWindows,
};
enum ImGuiHoveredFlags_ {
    ImGuiHoveredFlags_None = 0, ImGuiHoveredFlags_ChildWindows = 1 << 0, ImGuiHoveredFlags_RootWindow = 1 << 1,
    ImGuiHoveredFlags_AnyWindow = 1 << 2, ImGuiHoveredFlags_NoPopupHierarchy = 1 << 3,
    ImGuiHoveredFlags_DockHierarchy = 1 << 4, ImGuiHoveredFlags_AllowWhenBlockedByPopup = 1 << 5,
    ImGuiHoveredFlags_AllowWhenBlockedByActiveItem = 1 << 7, ImGuiHoveredFlags_AllowWhenOverlappedByItem = 1 << 8,
    ImGuiHoveredFlags_AllowWhenOverlappedByWindow = 1 << 9, ImGuiHoveredFlags_AllowWhenDisabled = 1 << 10,
    ImGuiHoveredFlags_NoNavOverride = 1 << 11,
    ImGuiHoveredFlags_AllowWhenOverlapped = ImGuiHoveredFlags_AllowWhenOverlappedByItem | ImGuiHoveredFlags_AllowWhenOverlappedByWindow,
    ImGuiHoveredFlags_RectOnly = ImGuiHoveredFlags_AllowWhenBlockedByPopup | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem | ImGuiHoveredFlags_AllowWhenOverlapped,
    ImGuiHoveredFlags_RootAndChildWindows = ImGuiHoveredFlags_RootWindow | ImGuiHoveredFlags_ChildWindows,
    ImGuiHoveredFlags_ForTooltip = 1 << 12, ImGuiHoveredFlags_Stationary = 1 << 13,
    ImGuiHoveredFlags_DelayNone = 1 << 14, ImGuiHoveredFlags_DelayShort = 1 << 15,
    ImGuiHoveredFlags_DelayNormal = 1 << 16, ImGuiHoveredFlags_NoSharedDelay = 1 << 17,
};
enum ImGuiDockNodeFlags_ {
    ImGuiDockNodeFlags_None = 0, ImGuiDockNodeFlags_KeepAliveOnly = 1 << 0,
    ImGuiDockNodeFlags_NoDockingOverCentralNode = 1 << 2, ImGuiDockNodeFlags_PassthruCentralNode = 1 << 3,
    ImGuiDockNodeFlags_NoDockingSplit = 1 << 4, ImGuiDockNodeFlags_NoResize = 1 << 5,
    ImGuiDockNodeFlags_AutoHideTabBar = 1 << 6, ImGuiDockNodeFlags_NoUndocking = 1 << 7,
};
enum ImGuiDragDropFlags_ {
    ImGuiDragDropFlags_None = 0, ImGuiDragDropFlags_SourceNoPreviewTooltip = 1 << 0,
    ImGuiDragDropFlags_SourceNoDisableHover = 1 << 1, ImGuiDragDropFlags_SourceNoHoldToOpenOthers = 1 << 2,
    ImGuiDragDropFlags_SourceAllowNullID = 1 << 3, ImGuiDragDropFlags_SourceExtern = 1 << 4,
    ImGuiDragDropFlags_PayloadAutoExpire = 1 << 5, ImGuiDragDropFlags_PayloadNoCrossContext = 1 << 6,
    ImGuiDragDropFlags_PayloadNoCrossProcess = 1 << 7, ImGuiDragDropFlags_AcceptBeforeDelivery = 1 << 10,
    ImGuiDragDropFlags_AcceptNoDrawDefaultRect = 1 << 11, ImGuiDragDropFlags_AcceptNoPreviewTooltip = 1 << 12,
    ImGuiDragDropFlags_AcceptPeekOnly = ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect,
};
enum ImGuiDataType_ {
    ImGuiDataType_S8, ImGuiDataType_U8, ImGuiDataType_S16, ImGuiDataType_U16, ImGuiDataType_S32, ImGuiDataType_U32,
    ImGuiDataType_S64, ImGuiDataType_U64, ImGuiDataType_Float, ImGuiDataType_Double, ImGuiDataType_Bool,
    ImGuiDataType_String, ImGuiDataType_COUNT
};
enum ImGuiDir : int {
    ImGuiDir_None = -1, ImGuiDir_Left = 0, ImGuiDir_Right = 1, ImGuiDir_Up = 2, ImGuiDir_Down = 3, ImGuiDir_COUNT
};
enum ImGuiSortDirection : ImU8 {
    ImGuiSortDirection_None = 0, ImGuiSortDirection_Ascending = 1, ImGuiSortDirection_Descending = 2
};
enum ImGuiKey : int {
    ImGuiKey_None = 0, ImGuiKey_NamedKey_BEGIN = 512, ImGuiKey_Tab = 512, ImGuiKey_LeftArrow, ImGuiKey_RightArrow,
    ImGuiKey_UpArrow, ImGuiKey_DownArrow, ImGuiKey_PageUp, ImGuiKey_PageDown, ImGuiKey_Home, ImGuiKey_End,
    ImGuiKey_Insert, ImGuiKey_Delete, ImGuiKey_Backspace, ImGuiKey_Space, ImGuiKey_Enter, ImGuiKey_Escape,
    ImGuiKey_LeftCtrl, ImGuiKey_LeftShift, ImGuiKey_LeftAlt, ImGuiKey_LeftSuper,
    ImGuiKey_RightCtrl, ImGuiKey_RightShift, ImGuiKey_RightAlt, ImGuiKey_RightSuper, ImGuiKey_Menu,
    ImGuiKey_0, ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4, ImGuiKey_5, ImGuiKey_6, ImGuiKey_7, ImGuiKey_8, ImGuiKey_9,
    ImGuiKey_A, ImGuiKey_B, ImGuiKey_C, ImGuiKey_D, ImGuiKey_E, ImGuiKey_F, ImGuiKey_G, ImGuiKey_H, ImGuiKey_I, ImGuiKey_J,
    ImGuiKey_K, ImGuiKey_L, ImGuiKey_M, ImGuiKey_N, ImGuiKey_O, ImGuiKey_P, ImGuiKey_Q, ImGuiKey_R, ImGuiKey_S, ImGuiKey_T,
    ImGuiKey_U, ImGuiKey_V, ImGuiKey_W, ImGuiKey_X, ImGuiKey_Y, ImGuiKey_Z,
    ImGuiKey_F1, ImGuiKey_F2, ImGuiKey_F3, ImGuiKey_F4, ImGuiKey_F5, ImGuiKey_F6,
    ImGuiKey_F7, ImGuiKey_F8, ImGuiKey_F9, ImGuiKey_F10, ImGuiKey_F11, ImGuiKey_F12,
    ImGuiKey_F13, ImGuiKey_F14, ImGuiKey_F15, ImGuiKey_F16, ImGuiKey_F17, ImGuiKey_F18,
    ImGuiKey_F19, ImGuiKey_F20, ImGuiKey_F21, ImGuiKey_F22, ImGuiKey_F23, ImGuiKey_F24, ImGuiKey_Apostrophe,
    ImGuiKey_Comma, ImGuiKey_Minus, ImGuiKey_Period, ImGuiKey_Slash, ImGuiKey_Semicolon, ImGuiKey_Equal,
    ImGuiKey_LeftBracket, ImGuiKey_Backslash, ImGuiKey_RightBracket, ImGuiKey_GraveAccent, ImGuiKey_CapsLock,
    ImGuiKey_ScrollLock, ImGuiKey_NumLock, ImGuiKey_PrintScreen, ImGuiKey_Pause,
    ImGuiKey_Keypad0, ImGuiKey_Keypad1, ImGuiKey_Keypad2, ImGuiKey_Keypad3, ImGuiKey_Keypad4,
    ImGuiKey_Keypad5, ImGuiKey_Keypad6, ImGuiKey_Keypad7, ImGuiKey_Keypad8, ImGuiKey_Keypad9, ImGuiKey_KeypadDecimal,
    ImGuiKey_KeypadDivide, ImGuiKey_KeypadMultiply, ImGuiKey_KeypadSubtract, ImGuiKey_KeypadAdd,
    ImGuiKey_KeypadEnter, ImGuiKey_KeypadEqual, ImGuiKey_AppBack, ImGuiKey_AppForward, ImGuiKey_GamepadStart,
    ImGuiKey_GamepadBack, ImGuiKey_GamepadFaceLeft, ImGuiKey_GamepadFaceRight, ImGuiKey_GamepadFaceUp,
    ImGuiKey_GamepadFaceDown, ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadDpadUp,
    ImGuiKey_GamepadDpadDown, ImGuiKey_GamepadL1, ImGuiKey_GamepadR1, ImGuiKey_GamepadL2, ImGuiKey_GamepadR2,
    ImGuiKey_GamepadL3, ImGuiKey_GamepadR3, ImGuiKey_GamepadLStickLeft, ImGuiKey_GamepadLStickRight,
    ImGuiKey_GamepadLStickUp, ImGuiKey_GamepadLStickDown, ImGuiKey_GamepadRStickLeft, ImGuiKey_GamepadRStickRight,
    ImGuiKey_GamepadRStickUp, ImGuiKey_GamepadRStickDown,
    ImGuiKey_MouseLeft, ImGuiKey_MouseRight, ImGuiKey_MouseMiddle, ImGuiKey_MouseX1, ImGuiKey_MouseX2, ImGuiKey_MouseWheelX, ImGuiKey_MouseWheelY,
    ImGuiKey_ReservedForModCtrl, ImGuiKey_ReservedForModShift, ImGuiKey_ReservedForModAlt, ImGuiKey_ReservedForModSuper,
    ImGuiKey_NamedKey_END, ImGuiMod_None = 0, ImGuiMod_Ctrl = 1 << 12, ImGuiMod_Shift = 1 << 13,
    ImGuiMod_Alt = 1 << 14, ImGuiMod_Super = 1 << 15, ImGuiMod_Mask_ = 0xF000,
    ImGuiKey_NamedKey_COUNT = ImGuiKey_NamedKey_END - ImGuiKey_NamedKey_BEGIN,
};
enum ImGuiInputFlags_ {
    ImGuiInputFlags_None = 0, ImGuiInputFlags_Repeat = 1 << 0, ImGuiInputFlags_RouteActive = 1 << 10,
    ImGuiInputFlags_RouteFocused = 1 << 11, ImGuiInputFlags_RouteGlobal = 1 << 12,
    ImGuiInputFlags_RouteAlways = 1 << 13, ImGuiInputFlags_RouteOverFocused = 1 << 14,
    ImGuiInputFlags_RouteOverActive = 1 << 15, ImGuiInputFlags_RouteUnlessBgFocused = 1 << 16,
    ImGuiInputFlags_RouteFromRootWindow = 1 << 17, ImGuiInputFlags_Tooltip = 1 << 18,
};
enum ImGuiConfigFlags_ {
    ImGuiConfigFlags_None = 0, ImGuiConfigFlags_NavEnableKeyboard = 1 << 0,
    ImGuiConfigFlags_NavEnableGamepad = 1 << 1, ImGuiConfigFlags_NoMouse = 1 << 4,
    ImGuiConfigFlags_NoMouseCursorChange = 1 << 5, ImGuiConfigFlags_NoKeyboard = 1 << 6,
    ImGuiConfigFlags_DockingEnable = 1 << 7, ImGuiConfigFlags_ViewportsEnable = 1 << 10,
    ImGuiConfigFlags_DpiEnableScaleViewports= 1 << 14, ImGuiConfigFlags_DpiEnableScaleFonts = 1 << 15,
    ImGuiConfigFlags_IsSRGB = 1 << 20, ImGuiConfigFlags_IsTouchScreen = 1 << 21,
};
enum ImGuiBackendFlags_ {
    ImGuiBackendFlags_None = 0, ImGuiBackendFlags_HasGamepad = 1 << 0, ImGuiBackendFlags_HasMouseCursors = 1 << 1,
    ImGuiBackendFlags_HasSetMousePos = 1 << 2, ImGuiBackendFlags_RendererHasVtxOffset = 1 << 3,
    ImGuiBackendFlags_PlatformHasViewports = 1 << 10, ImGuiBackendFlags_HasMouseHoveredViewport=1 << 11,
    ImGuiBackendFlags_RendererHasViewports = 1 << 12,
};
enum ImGuiCol_ {
    ImGuiCol_Text, ImGuiCol_TextDisabled, ImGuiCol_WindowBg, ImGuiCol_ChildBg, ImGuiCol_PopupBg, ImGuiCol_Border,
    ImGuiCol_BorderShadow, ImGuiCol_FrameBg, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBgActive, ImGuiCol_TitleBg,
    ImGuiCol_TitleBgActive, ImGuiCol_TitleBgCollapsed, ImGuiCol_MenuBarBg, ImGuiCol_ScrollbarBg,
    ImGuiCol_ScrollbarGrab, ImGuiCol_ScrollbarGrabHovered, ImGuiCol_ScrollbarGrabActive, ImGuiCol_CheckMark,
    ImGuiCol_SliderGrab, ImGuiCol_SliderGrabActive, ImGuiCol_Button, ImGuiCol_ButtonHovered, ImGuiCol_ButtonActive,
    ImGuiCol_Header, ImGuiCol_HeaderHovered, ImGuiCol_HeaderActive, ImGuiCol_Separator, ImGuiCol_SeparatorHovered,
    ImGuiCol_SeparatorActive, ImGuiCol_ResizeGrip, ImGuiCol_ResizeGripHovered, ImGuiCol_ResizeGripActive,
    ImGuiCol_TabHovered, ImGuiCol_Tab, ImGuiCol_TabSelected, ImGuiCol_TabSelectedOverline, ImGuiCol_TabDimmed,
    ImGuiCol_TabDimmedSelected, ImGuiCol_TabDimmedSelectedOverline, ImGuiCol_DockingPreview, ImGuiCol_DockingEmptyBg,
    ImGuiCol_PlotLines, ImGuiCol_PlotLinesHovered, ImGuiCol_PlotHistogram, ImGuiCol_PlotHistogramHovered,
    ImGuiCol_TableHeaderBg, ImGuiCol_TableBorderStrong, ImGuiCol_TableBorderLight, ImGuiCol_TableRowBg,
    ImGuiCol_TableRowBgAlt, ImGuiCol_TextLink, ImGuiCol_TextSelectedBg, ImGuiCol_DragDropTarget, ImGuiCol_NavCursor,
    ImGuiCol_NavWindowingHighlight, ImGuiCol_NavWindowingDimBg, ImGuiCol_ModalWindowDimBg, ImGuiCol_COUNT,
};
enum ImGuiStyleVar_ {
    ImGuiStyleVar_Alpha, ImGuiStyleVar_DisabledAlpha, ImGuiStyleVar_WindowPadding, ImGuiStyleVar_WindowRounding,
    ImGuiStyleVar_WindowBorderSize, ImGuiStyleVar_WindowMinSize, ImGuiStyleVar_WindowTitleAlign,
    ImGuiStyleVar_ChildRounding, ImGuiStyleVar_ChildBorderSize, ImGuiStyleVar_PopupRounding,
    ImGuiStyleVar_PopupBorderSize, ImGuiStyleVar_FramePadding, ImGuiStyleVar_FrameRounding,
    ImGuiStyleVar_FrameBorderSize, ImGuiStyleVar_ItemSpacing, ImGuiStyleVar_ItemInnerSpacing,
    ImGuiStyleVar_IndentSpacing, ImGuiStyleVar_CellPadding, ImGuiStyleVar_ScrollbarSize,
    ImGuiStyleVar_ScrollbarRounding, ImGuiStyleVar_GrabMinSize, ImGuiStyleVar_GrabRounding,
    ImGuiStyleVar_TabRounding, ImGuiStyleVar_TabBorderSize, ImGuiStyleVar_TabBarBorderSize,
    ImGuiStyleVar_TabBarOverlineSize, ImGuiStyleVar_TableAngledHeadersAngle,
    ImGuiStyleVar_TableAngledHeadersTextAlign, ImGuiStyleVar_ButtonTextAlign, ImGuiStyleVar_SelectableTextAlign,
    ImGuiStyleVar_SeparatorTextBorderSize, ImGuiStyleVar_SeparatorTextAlign, ImGuiStyleVar_SeparatorTextPadding,
    ImGuiStyleVar_DockingSeparatorSize, ImGuiStyleVar_COUNT
};
enum ImGuiButtonFlags_ {
    ImGuiButtonFlags_None = 0, ImGuiButtonFlags_MouseButtonLeft = 1 << 0, ImGuiButtonFlags_MouseButtonRight = 1 << 1,
    ImGuiButtonFlags_MouseButtonMiddle = 1 << 2,
    ImGuiButtonFlags_MouseButtonMask_ = ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle,
    ImGuiButtonFlags_EnableNav = 1 << 3,
};
enum ImGuiColorEditFlags_ {
    ImGuiColorEditFlags_None = 0, ImGuiColorEditFlags_NoAlpha = 1 << 1, ImGuiColorEditFlags_NoPicker = 1 << 2,
    ImGuiColorEditFlags_NoOptions = 1 << 3, ImGuiColorEditFlags_NoSmallPreview = 1 << 4,
    ImGuiColorEditFlags_NoInputs = 1 << 5, ImGuiColorEditFlags_NoTooltip = 1 << 6,
    ImGuiColorEditFlags_NoLabel = 1 << 7, ImGuiColorEditFlags_NoSidePreview = 1 << 8,
    ImGuiColorEditFlags_NoDragDrop = 1 << 9, ImGuiColorEditFlags_NoBorder = 1 << 10,
    ImGuiColorEditFlags_AlphaBar = 1 << 16, ImGuiColorEditFlags_AlphaPreview = 1 << 17,
    ImGuiColorEditFlags_AlphaPreviewHalf= 1 << 18, ImGuiColorEditFlags_HDR = 1 << 19,
    ImGuiColorEditFlags_DisplayRGB = 1 << 20, ImGuiColorEditFlags_DisplayHSV = 1 << 21,
    ImGuiColorEditFlags_DisplayHex = 1 << 22, ImGuiColorEditFlags_Uint8 = 1 << 23,
    ImGuiColorEditFlags_Float = 1 << 24, ImGuiColorEditFlags_PickerHueBar = 1 << 25,
    ImGuiColorEditFlags_PickerHueWheel = 1 << 26, ImGuiColorEditFlags_InputRGB = 1 << 27,
    ImGuiColorEditFlags_InputHSV = 1 << 28,
    ImGuiColorEditFlags_DefaultOptions_ = ImGuiColorEditFlags_Uint8 | ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_InputRGB | ImGuiColorEditFlags_PickerHueBar,
    ImGuiColorEditFlags_DisplayMask_ = ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_DisplayHSV | ImGuiColorEditFlags_DisplayHex,
    ImGuiColorEditFlags_DataTypeMask_ = ImGuiColorEditFlags_Uint8 | ImGuiColorEditFlags_Float,
    ImGuiColorEditFlags_PickerMask_ = ImGuiColorEditFlags_PickerHueWheel | ImGuiColorEditFlags_PickerHueBar,
    ImGuiColorEditFlags_InputMask_ = ImGuiColorEditFlags_InputRGB | ImGuiColorEditFlags_InputHSV,
};
enum ImGuiSliderFlags_ {
    ImGuiSliderFlags_None = 0, ImGuiSliderFlags_Logarithmic = 1 << 5, ImGuiSliderFlags_NoRoundToFormat = 1 << 6,
    ImGuiSliderFlags_NoInput = 1 << 7, ImGuiSliderFlags_WrapAround = 1 << 8, ImGuiSliderFlags_ClampOnInput = 1 << 9,
    ImGuiSliderFlags_ClampZeroRange = 1 << 10, ImGuiSliderFlags_NoSpeedTweaks = 1 << 11,
    ImGuiSliderFlags_AlwaysClamp = ImGuiSliderFlags_ClampOnInput | ImGuiSliderFlags_ClampZeroRange,
    ImGuiSliderFlags_InvalidMask_ = 0x7000000F,
};
enum ImGuiMouseButton_ {
    ImGuiMouseButton_Left = 0, ImGuiMouseButton_Right = 1, ImGuiMouseButton_Middle = 2, ImGuiMouseButton_COUNT = 5
};
enum ImGuiMouseCursor_ {
    ImGuiMouseCursor_None = -1, ImGuiMouseCursor_Arrow = 0, ImGuiMouseCursor_TextInput, ImGuiMouseCursor_ResizeAll,
    ImGuiMouseCursor_ResizeNS, ImGuiMouseCursor_ResizeEW, ImGuiMouseCursor_ResizeNESW, ImGuiMouseCursor_ResizeNWSE,
    ImGuiMouseCursor_Hand, ImGuiMouseCursor_NotAllowed, ImGuiMouseCursor_COUNT
};
enum ImGuiMouseSource : int {
    ImGuiMouseSource_Mouse = 0, ImGuiMouseSource_TouchScreen, ImGuiMouseSource_Pen, ImGuiMouseSource_COUNT
};
enum ImGuiCond_ {
    ImGuiCond_None = 0, ImGuiCond_Always = 1 << 0, ImGuiCond_Once = 1 << 1, ImGuiCond_FirstUseEver = 1 << 2,
    ImGuiCond_Appearing = 1 << 3,
};
enum ImGuiTableFlags_ {
    ImGuiTableFlags_None = 0, ImGuiTableFlags_Resizable = 1 << 0, ImGuiTableFlags_Reorderable = 1 << 1,
    ImGuiTableFlags_Hideable = 1 << 2, ImGuiTableFlags_Sortable = 1 << 3, ImGuiTableFlags_NoSavedSettings = 1 << 4,
    ImGuiTableFlags_ContextMenuInBody = 1 << 5, ImGuiTableFlags_RowBg = 1 << 6,
    ImGuiTableFlags_BordersInnerH = 1 << 7, ImGuiTableFlags_BordersOuterH = 1 << 8,
    ImGuiTableFlags_BordersInnerV = 1 << 9, ImGuiTableFlags_BordersOuterV = 1 << 10,
    ImGuiTableFlags_BordersH = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_BordersOuterH,
    ImGuiTableFlags_BordersV = ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersOuterV,
    ImGuiTableFlags_BordersInner = ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersInnerH,
    ImGuiTableFlags_BordersOuter = ImGuiTableFlags_BordersOuterV | ImGuiTableFlags_BordersOuterH,
    ImGuiTableFlags_Borders = ImGuiTableFlags_BordersInner | ImGuiTableFlags_BordersOuter,
    ImGuiTableFlags_NoBordersInBody = 1 << 11, ImGuiTableFlags_NoBordersInBodyUntilResize = 1 << 12,
    ImGuiTableFlags_SizingFixedFit = 1 << 13, ImGuiTableFlags_SizingFixedSame = 2 << 13,
    ImGuiTableFlags_SizingStretchProp = 3 << 13, ImGuiTableFlags_SizingStretchSame = 4 << 13,
    ImGuiTableFlags_NoHostExtendX = 1 << 16, ImGuiTableFlags_NoHostExtendY = 1 << 17,
    ImGuiTableFlags_NoKeepColumnsVisible = 1 << 18, ImGuiTableFlags_PreciseWidths = 1 << 19,
    ImGuiTableFlags_NoClip = 1 << 20, ImGuiTableFlags_PadOuterX = 1 << 21, ImGuiTableFlags_NoPadOuterX = 1 << 22,
    ImGuiTableFlags_NoPadInnerX = 1 << 23, ImGuiTableFlags_ScrollX = 1 << 24, ImGuiTableFlags_ScrollY = 1 << 25,
    ImGuiTableFlags_SortMulti = 1 << 26, ImGuiTableFlags_SortTristate = 1 << 27,
    ImGuiTableFlags_HighlightHoveredColumn = 1 << 28,
    ImGuiTableFlags_SizingMask_ = ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_SizingFixedSame | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_SizingStretchSame,
};
enum ImGuiTableColumnFlags_ {
    ImGuiTableColumnFlags_None = 0, ImGuiTableColumnFlags_Disabled = 1 << 0,
    ImGuiTableColumnFlags_DefaultHide = 1 << 1, ImGuiTableColumnFlags_DefaultSort = 1 << 2,
    ImGuiTableColumnFlags_WidthStretch = 1 << 3, ImGuiTableColumnFlags_WidthFixed = 1 << 4,
    ImGuiTableColumnFlags_NoResize = 1 << 5, ImGuiTableColumnFlags_NoReorder = 1 << 6,
    ImGuiTableColumnFlags_NoHide = 1 << 7, ImGuiTableColumnFlags_NoClip = 1 << 8,
    ImGuiTableColumnFlags_NoSort = 1 << 9, ImGuiTableColumnFlags_NoSortAscending = 1 << 10,
    ImGuiTableColumnFlags_NoSortDescending = 1 << 11, ImGuiTableColumnFlags_NoHeaderLabel = 1 << 12,
    ImGuiTableColumnFlags_NoHeaderWidth = 1 << 13, ImGuiTableColumnFlags_PreferSortAscending = 1 << 14,
    ImGuiTableColumnFlags_PreferSortDescending = 1 << 15, ImGuiTableColumnFlags_IndentEnable = 1 << 16,
    ImGuiTableColumnFlags_IndentDisable = 1 << 17, ImGuiTableColumnFlags_AngledHeader = 1 << 18,
    ImGuiTableColumnFlags_IsEnabled = 1 << 24, ImGuiTableColumnFlags_IsVisible = 1 << 25,
    ImGuiTableColumnFlags_IsSorted = 1 << 26, ImGuiTableColumnFlags_IsHovered = 1 << 27,
    ImGuiTableColumnFlags_WidthMask_ = ImGuiTableColumnFlags_WidthStretch | ImGuiTableColumnFlags_WidthFixed,
    ImGuiTableColumnFlags_IndentMask_ = ImGuiTableColumnFlags_IndentEnable | ImGuiTableColumnFlags_IndentDisable,
    ImGuiTableColumnFlags_StatusMask_ = ImGuiTableColumnFlags_IsEnabled | ImGuiTableColumnFlags_IsVisible | ImGuiTableColumnFlags_IsSorted | ImGuiTableColumnFlags_IsHovered,
    ImGuiTableColumnFlags_NoDirectResize_ = 1 << 30,
};
enum ImGuiTableRowFlags_ {
    ImGuiTableRowFlags_None = 0, ImGuiTableRowFlags_Headers = 1 << 0,
};
enum ImGuiTableBgTarget_ {
    ImGuiTableBgTarget_None = 0, ImGuiTableBgTarget_RowBg0 = 1, ImGuiTableBgTarget_RowBg1 = 2,
    ImGuiTableBgTarget_CellBg = 3,
};
enum ImGuiMultiSelectFlags_ {
    ImGuiMultiSelectFlags_None = 0, ImGuiMultiSelectFlags_SingleSelect = 1 << 0,
    ImGuiMultiSelectFlags_NoSelectAll = 1 << 1, ImGuiMultiSelectFlags_NoRangeSelect = 1 << 2,
    ImGuiMultiSelectFlags_NoAutoSelect = 1 << 3, ImGuiMultiSelectFlags_NoAutoClear = 1 << 4,
    ImGuiMultiSelectFlags_NoAutoClearOnReselect = 1 << 5, ImGuiMultiSelectFlags_BoxSelect1d = 1 << 6,
    ImGuiMultiSelectFlags_BoxSelect2d = 1 << 7, ImGuiMultiSelectFlags_BoxSelectNoScroll = 1 << 8,
    ImGuiMultiSelectFlags_ClearOnEscape = 1 << 9, ImGuiMultiSelectFlags_ClearOnClickVoid = 1 << 10,
    ImGuiMultiSelectFlags_ScopeWindow = 1 << 11, ImGuiMultiSelectFlags_ScopeRect = 1 << 12,
    ImGuiMultiSelectFlags_SelectOnClick = 1 << 13, ImGuiMultiSelectFlags_SelectOnClickRelease = 1 << 14,
    ImGuiMultiSelectFlags_NavWrapX = 1 << 16,
};
enum ImGuiSelectionRequestType {
    ImGuiSelectionRequestType_None = 0, ImGuiSelectionRequestType_SetAll, ImGuiSelectionRequestType_SetRange,
};
enum ImGuiViewportFlags_ {
    ImGuiViewportFlags_None = 0, ImGuiViewportFlags_IsPlatformWindow = 1 << 0,
    ImGuiViewportFlags_IsPlatformMonitor = 1 << 1, ImGuiViewportFlags_OwnedByApp = 1 << 2,
    ImGuiViewportFlags_NoDecoration = 1 << 3, ImGuiViewportFlags_NoTaskBarIcon = 1 << 4,
    ImGuiViewportFlags_NoFocusOnAppearing = 1 << 5, ImGuiViewportFlags_NoFocusOnClick = 1 << 6,
    ImGuiViewportFlags_NoInputs = 1 << 7, ImGuiViewportFlags_NoRendererClear = 1 << 8,
    ImGuiViewportFlags_NoAutoMerge = 1 << 9, ImGuiViewportFlags_TopMost = 1 << 10,
    ImGuiViewportFlags_CanHostOtherWindows = 1 << 11, ImGuiViewportFlags_IsMinimized = 1 << 12,
    ImGuiViewportFlags_IsFocused = 1 << 13,
};
enum ImGuiItemFlagsPrivate_ {
    ImGuiItemFlags_Disabled = 1 << 10, ImGuiItemFlags_ReadOnly = 1 << 11, ImGuiItemFlags_MixedValue = 1 << 12,
    ImGuiItemFlags_NoWindowHoverableCheck = 1 << 13, ImGuiItemFlags_AllowOverlap = 1 << 14,
    ImGuiItemFlags_NoNavDisableMouseHover = 1 << 15, ImGuiItemFlags_NoMarkEdited = 1 << 16,
    ImGuiItemFlags_Inputable = 1 << 20, ImGuiItemFlags_HasSelectionUserData = 1 << 21,
    ImGuiItemFlags_IsMultiSelect = 1 << 22, ImGuiItemFlags_Default_ = ImGuiItemFlags_AutoClosePopups,
};
enum ImGuiItemStatusFlags_ {
    ImGuiItemStatusFlags_None = 0, ImGuiItemStatusFlags_HoveredRect = 1 << 0,
    ImGuiItemStatusFlags_HasDisplayRect = 1 << 1, ImGuiItemStatusFlags_Edited = 1 << 2,
    ImGuiItemStatusFlags_ToggledSelection = 1 << 3, ImGuiItemStatusFlags_ToggledOpen = 1 << 4,
    ImGuiItemStatusFlags_HasDeactivated = 1 << 5, ImGuiItemStatusFlags_Deactivated = 1 << 6,
    ImGuiItemStatusFlags_HoveredWindow = 1 << 7, ImGuiItemStatusFlags_Visible = 1 << 8,
    ImGuiItemStatusFlags_HasClipRect = 1 << 9, ImGuiItemStatusFlags_HasShortcut = 1 << 10,
    ImGuiItemStatusFlags_Openable = 1 << 20, ImGuiItemStatusFlags_Opened = 1 << 21,
    ImGuiItemStatusFlags_Checkable = 1 << 22, ImGuiItemStatusFlags_Checked = 1 << 23,
    ImGuiItemStatusFlags_Inputable = 1 << 24,
};
enum ImGuiHoveredFlagsPrivate_ {
   
    ImGuiHoveredFlags_DelayMask_ = ImGuiHoveredFlags_DelayNone | ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay,
    ImGuiHoveredFlags_AllowedMaskForIsWindowHovered = ImGuiHoveredFlags_ChildWindows | ImGuiHoveredFlags_RootWindow | ImGuiHoveredFlags_AnyWindow | ImGuiHoveredFlags_NoPopupHierarchy | ImGuiHoveredFlags_DockHierarchy | ImGuiHoveredFlags_AllowWhenBlockedByPopup | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem | ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_Stationary,
    ImGuiHoveredFlags_AllowedMaskForIsItemHovered = ImGuiHoveredFlags_AllowWhenBlockedByPopup | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem | ImGuiHoveredFlags_AllowWhenOverlapped | ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_NoNavOverride | ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_Stationary | ImGuiHoveredFlags_DelayMask_,
};
enum ImGuiInputTextFlagsPrivate_ {
    ImGuiInputTextFlags_Multiline = 1 << 26, ImGuiInputTextFlags_MergedItem = 1 << 27,
    ImGuiInputTextFlags_LocalizeDecimalPoint= 1 << 28,
};
enum ImGuiButtonFlagsPrivate_ {
    ImGuiButtonFlags_PressedOnClick = 1 << 4, ImGuiButtonFlags_PressedOnClickRelease = 1 << 5,
    ImGuiButtonFlags_PressedOnClickReleaseAnywhere = 1 << 6, ImGuiButtonFlags_PressedOnRelease = 1 << 7,
    ImGuiButtonFlags_PressedOnDoubleClick = 1 << 8, ImGuiButtonFlags_PressedOnDragDropHold = 1 << 9,
    ImGuiButtonFlags_FlattenChildren = 1 << 11, ImGuiButtonFlags_AllowOverlap = 1 << 12,
    ImGuiButtonFlags_AlignTextBaseLine = 1 << 15, ImGuiButtonFlags_NoKeyModsAllowed = 1 << 16,
    ImGuiButtonFlags_NoHoldingActiveId = 1 << 17, ImGuiButtonFlags_NoNavFocus = 1 << 18,
    ImGuiButtonFlags_NoHoveredOnFocus = 1 << 19, ImGuiButtonFlags_NoSetKeyOwner = 1 << 20,
    ImGuiButtonFlags_NoTestKeyOwner = 1 << 21,
    ImGuiButtonFlags_PressedOnMask_ = ImGuiButtonFlags_PressedOnClick | ImGuiButtonFlags_PressedOnClickRelease | ImGuiButtonFlags_PressedOnClickReleaseAnywhere | ImGuiButtonFlags_PressedOnRelease | ImGuiButtonFlags_PressedOnDoubleClick | ImGuiButtonFlags_PressedOnDragDropHold,
    ImGuiButtonFlags_PressedOnDefault_ = ImGuiButtonFlags_PressedOnClickRelease,
};
enum ImGuiComboFlagsPrivate_ {
    ImGuiComboFlags_CustomPreview = 1 << 20,
};
enum ImGuiSliderFlagsPrivate_ {
    ImGuiSliderFlags_Vertical = 1 << 20, ImGuiSliderFlags_ReadOnly = 1 << 21,
};
enum ImGuiSelectableFlagsPrivate_ {
    ImGuiSelectableFlags_NoHoldingActiveID = 1 << 20, ImGuiSelectableFlags_SelectOnNav = 1 << 21,
    ImGuiSelectableFlags_SelectOnClick = 1 << 22, ImGuiSelectableFlags_SelectOnRelease = 1 << 23,
    ImGuiSelectableFlags_SpanAvailWidth = 1 << 24, ImGuiSelectableFlags_SetNavIdOnHover = 1 << 25,
    ImGuiSelectableFlags_NoPadWithHalfSpacing = 1 << 26, ImGuiSelectableFlags_NoSetKeyOwner = 1 << 27,
};
enum ImGuiTreeNodeFlagsPrivate_ {
    ImGuiTreeNodeFlags_ClipLabelForTrailingButton = 1 << 28, ImGuiTreeNodeFlags_UpsideDownArrow = 1 << 29,
    ImGuiTreeNodeFlags_OpenOnMask_ = ImGuiTreeNodeFlags_OpenOnDoubleClick | ImGuiTreeNodeFlags_OpenOnArrow,
};
enum ImGuiSeparatorFlags_ {
    ImGuiSeparatorFlags_None = 0, ImGuiSeparatorFlags_Horizontal = 1 << 0, ImGuiSeparatorFlags_Vertical = 1 << 1,
    ImGuiSeparatorFlags_SpanAllColumns = 1 << 2,
};
enum ImGuiFocusRequestFlags_ {
    ImGuiFocusRequestFlags_None = 0, ImGuiFocusRequestFlags_RestoreFocusedChild = 1 << 0,
    ImGuiFocusRequestFlags_UnlessBelowModal = 1 << 1,
};
enum ImGuiAxis {
    ImGuiAxis_None = -1, ImGuiAxis_X = 0, ImGuiAxis_Y = 1
};
enum ImGuiPopupPositionPolicy {
    ImGuiPopupPositionPolicy_Default, ImGuiPopupPositionPolicy_ComboBox, ImGuiPopupPositionPolicy_Tooltip,
};
enum ImGuiInputSource {
    ImGuiInputSource_None = 0, ImGuiInputSource_Mouse, ImGuiInputSource_Keyboard, ImGuiInputSource_Gamepad,
    ImGuiInputSource_COUNT
};
enum ImGuiInputFlagsPrivate_ {
    ImGuiInputFlags_RepeatRateDefault = 1 << 1, ImGuiInputFlags_RepeatRateNavMove = 1 << 2,
    ImGuiInputFlags_RepeatRateNavTweak = 1 << 3, ImGuiInputFlags_RepeatUntilRelease = 1 << 4,
    ImGuiInputFlags_RepeatUntilKeyModsChange = 1 << 5, ImGuiInputFlags_RepeatUntilKeyModsChangeFromNone = 1 << 6,
    ImGuiInputFlags_RepeatUntilOtherKeyPress = 1 << 7, ImGuiInputFlags_LockThisFrame = 1 << 20,
    ImGuiInputFlags_LockUntilRelease = 1 << 21, ImGuiInputFlags_CondHovered = 1 << 22,
    ImGuiInputFlags_CondActive = 1 << 23,
    ImGuiInputFlags_CondDefault_ = ImGuiInputFlags_CondHovered | ImGuiInputFlags_CondActive,
    ImGuiInputFlags_RepeatRateMask_ = ImGuiInputFlags_RepeatRateDefault | ImGuiInputFlags_RepeatRateNavMove | ImGuiInputFlags_RepeatRateNavTweak,
    ImGuiInputFlags_RepeatUntilMask_ = ImGuiInputFlags_RepeatUntilRelease | ImGuiInputFlags_RepeatUntilKeyModsChange | ImGuiInputFlags_RepeatUntilKeyModsChangeFromNone | ImGuiInputFlags_RepeatUntilOtherKeyPress,
    ImGuiInputFlags_RepeatMask_ = ImGuiInputFlags_Repeat | ImGuiInputFlags_RepeatRateMask_ | ImGuiInputFlags_RepeatUntilMask_,
    ImGuiInputFlags_CondMask_ = ImGuiInputFlags_CondHovered | ImGuiInputFlags_CondActive,
    ImGuiInputFlags_RouteTypeMask_ = ImGuiInputFlags_RouteActive | ImGuiInputFlags_RouteFocused | ImGuiInputFlags_RouteGlobal | ImGuiInputFlags_RouteAlways,
    ImGuiInputFlags_RouteOptionsMask_ = ImGuiInputFlags_RouteOverFocused | ImGuiInputFlags_RouteOverActive | ImGuiInputFlags_RouteUnlessBgFocused | ImGuiInputFlags_RouteFromRootWindow,
    ImGuiInputFlags_SupportedByIsKeyPressed = ImGuiInputFlags_RepeatMask_,
    ImGuiInputFlags_SupportedByIsMouseClicked = ImGuiInputFlags_Repeat,
    ImGuiInputFlags_SupportedByShortcut = ImGuiInputFlags_RepeatMask_ | ImGuiInputFlags_RouteTypeMask_ | ImGuiInputFlags_RouteOptionsMask_,
    ImGuiInputFlags_SupportedBySetNextItemShortcut = ImGuiInputFlags_RepeatMask_ | ImGuiInputFlags_RouteTypeMask_ | ImGuiInputFlags_RouteOptionsMask_ | ImGuiInputFlags_Tooltip,
    ImGuiInputFlags_SupportedBySetKeyOwner = ImGuiInputFlags_LockThisFrame | ImGuiInputFlags_LockUntilRelease,
    ImGuiInputFlags_SupportedBySetItemKeyOwner = ImGuiInputFlags_SupportedBySetKeyOwner | ImGuiInputFlags_CondMask_,
};
enum ImGuiScrollFlags_ {
    ImGuiScrollFlags_None = 0, ImGuiScrollFlags_KeepVisibleEdgeX = 1 << 0,
    ImGuiScrollFlags_KeepVisibleEdgeY = 1 << 1, ImGuiScrollFlags_KeepVisibleCenterX = 1 << 2,
    ImGuiScrollFlags_KeepVisibleCenterY = 1 << 3, ImGuiScrollFlags_AlwaysCenterX = 1 << 4,
    ImGuiScrollFlags_AlwaysCenterY = 1 << 5, ImGuiScrollFlags_NoScrollParent = 1 << 6,
    ImGuiScrollFlags_MaskX_ = ImGuiScrollFlags_KeepVisibleEdgeX | ImGuiScrollFlags_KeepVisibleCenterX | ImGuiScrollFlags_AlwaysCenterX,
    ImGuiScrollFlags_MaskY_ = ImGuiScrollFlags_KeepVisibleEdgeY | ImGuiScrollFlags_KeepVisibleCenterY | ImGuiScrollFlags_AlwaysCenterY,
};
enum ImGuiNavRenderCursorFlags_ {
    ImGuiNavRenderCursorFlags_None = 0, ImGuiNavRenderCursorFlags_Compact = 1 << 1,
    ImGuiNavRenderCursorFlags_AlwaysDraw = 1 << 2, ImGuiNavRenderCursorFlags_NoRounding = 1 << 3,
};
enum ImGuiDockNodeFlagsPrivate_ {
    ImGuiDockNodeFlags_DockSpace = 1 << 10, ImGuiDockNodeFlags_CentralNode = 1 << 11,
    ImGuiDockNodeFlags_NoTabBar = 1 << 12, ImGuiDockNodeFlags_HiddenTabBar = 1 << 13,
    ImGuiDockNodeFlags_NoWindowMenuButton = 1 << 14, ImGuiDockNodeFlags_NoCloseButton = 1 << 15,
    ImGuiDockNodeFlags_NoResizeX = 1 << 16, ImGuiDockNodeFlags_NoResizeY = 1 << 17,
    ImGuiDockNodeFlags_DockedWindowsInFocusRoute= 1 << 18, ImGuiDockNodeFlags_NoDockingSplitOther = 1 << 19,
    ImGuiDockNodeFlags_NoDockingOverMe = 1 << 20, ImGuiDockNodeFlags_NoDockingOverOther = 1 << 21,
    ImGuiDockNodeFlags_NoDockingOverEmpty = 1 << 22,
    ImGuiDockNodeFlags_NoDocking = ImGuiDockNodeFlags_NoDockingOverMe | ImGuiDockNodeFlags_NoDockingOverOther | ImGuiDockNodeFlags_NoDockingOverEmpty | ImGuiDockNodeFlags_NoDockingSplit | ImGuiDockNodeFlags_NoDockingSplitOther,
    ImGuiDockNodeFlags_SharedFlagsInheritMask_ = ~0,
    ImGuiDockNodeFlags_NoResizeFlagsMask_ = (int)ImGuiDockNodeFlags_NoResize | ImGuiDockNodeFlags_NoResizeX | ImGuiDockNodeFlags_NoResizeY,
    ImGuiDockNodeFlags_LocalFlagsTransferMask_ = (int)ImGuiDockNodeFlags_NoDockingSplit | ImGuiDockNodeFlags_NoResizeFlagsMask_ | (int)ImGuiDockNodeFlags_AutoHideTabBar | ImGuiDockNodeFlags_CentralNode | ImGuiDockNodeFlags_NoTabBar | ImGuiDockNodeFlags_HiddenTabBar | ImGuiDockNodeFlags_NoWindowMenuButton | ImGuiDockNodeFlags_NoCloseButton,
    ImGuiDockNodeFlags_SavedFlagsMask_ = ImGuiDockNodeFlags_NoResizeFlagsMask_ | ImGuiDockNodeFlags_DockSpace | ImGuiDockNodeFlags_CentralNode | ImGuiDockNodeFlags_NoTabBar | ImGuiDockNodeFlags_HiddenTabBar | ImGuiDockNodeFlags_NoWindowMenuButton | ImGuiDockNodeFlags_NoCloseButton,
};
enum ImGuiTabBarFlagsPrivate_ {
    ImGuiTabBarFlags_DockNode = 1 << 20, ImGuiTabBarFlags_IsFocused = 1 << 21,
    ImGuiTabBarFlags_SaveSettings = 1 << 22,
};
enum ImGuiTabItemFlagsPrivate_ {
    ImGuiTabItemFlags_SectionMask_ = ImGuiTabItemFlags_Leading | ImGuiTabItemFlags_Trailing,
    ImGuiTabItemFlags_NoCloseButton = 1 << 20, ImGuiTabItemFlags_Button = 1 << 21,
    ImGuiTabItemFlags_Unsorted = 1 << 22,
};

struct ImGuiContext;
struct ImGuiWindow;
struct ImGuiTable;
struct ImGuiTabBar;
struct ImGuiDockNode;
struct ImGuiInputTextState;
struct ImGuiInputTextCallbackData;
struct ImGuiViewport;
struct ImFont;
struct ImFontAtlas;
struct ImDrawList;
struct ImDrawData;
struct ImDrawListSharedData;
typedef int ImDrawFlags;
typedef int ImDrawListFlags;
struct ImDrawCmd;
typedef int (*ImGuiInputTextCallback)(ImGuiInputTextCallbackData* data);
typedef void* (*ImGuiMemAllocFunc)(size_t size, void* user_data);
typedef void (*ImGuiMemFreeFunc)(void* memory, void* user_data);

//------------------------------------------------------- numbers

template <typename T> inline T ImMin(T a, T b) { return a < b ? a : b; }
template <typename T> inline T ImMax(T a, T b) { return a >= b ? a : b; }
template <typename T> inline T ImClamp(T v, T low, T high) { return v < low ? low : v > high ? high : v; }
template <typename T> inline T ImLerp(T a, T b, float t) { return (T)(a + (b - a) * t); }
template <typename T> inline void ImSwap(T& a, T& b) { T c = a; a = b; b = c; }
inline float ImSaturate(float f) { return f < 0.0f ? 0.0f : f > 1.0f ? 1.0f : f; }
inline float ImTrunc(float f) { return (float)(int)f; }
inline float ImFloor(float f) { return (float)((f >= 0 || (float)(int)f == f) ? (int)f : (int)f - 1); }
inline int   ImAbs(int x) { return x < 0 ? -x : x; }
inline float ImAbs(float x) { return fabsf(x); }
inline double ImAbs(double x) { return fabs(x); }
inline float ImPow(float x, float y) { return powf(x, y); }
inline double ImPow(double x, double y) { return pow(x, y); }
inline float ImLog(float x) { return logf(x); }
inline float ImFabs(float x) { return fabsf(x); }
inline float ImSqrt(float x) { return sqrtf(x); }
inline float ImFmod(float x, float y) { return fmodf(x, y); }
inline float ImCos(float x) { return cosf(x); }
inline float ImSin(float x) { return sinf(x); }
inline float ImAcos(float x) { return acosf(x); }
inline float ImAtan2(float y, float x) { return atan2f(y, x); }
inline float ImCeil(float x) { return ceilf(x); }
inline float ImRsqrt(float x) { return 1.0f / sqrtf(x); }
constexpr float IM_TRUNC(float v) { return (float)(int)v; }
constexpr float IM_ROUND(float v) { return (float)(int)(v + 0.5f); }
inline int IM_F32_TO_INT8_SAT(float v) { return (int)(ImSaturate(v) * 255.0f + 0.5f); }
inline bool ImIsPowerOfTwo(int v) { return v != 0 && (v & (v - 1)) == 0; }

struct ImVec2
{
    float x, y;
    constexpr ImVec2() : x(0.0f), y(0.0f) {}
    constexpr ImVec2(float _x, float _y) : x(_x), y(_y) {}
    float& operator[](size_t i) { return (&x)[i]; }
    float  operator[](size_t i) const { return (&x)[i]; }
};
struct ImVec4
{
    float x, y, z, w;
    constexpr ImVec4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    constexpr ImVec4(float _x, float _y, float _z, float _w) : x(_x), y(_y), z(_z), w(_w) {}
};
inline ImVec2  operator*(const ImVec2& a, float b) { return ImVec2(a.x * b, a.y * b); }
inline ImVec2  operator/(const ImVec2& a, float b) { return ImVec2(a.x / b, a.y / b); }
inline ImVec2  operator+(const ImVec2& a, const ImVec2& b) { return ImVec2(a.x + b.x, a.y + b.y); }
inline ImVec2  operator-(const ImVec2& a, const ImVec2& b) { return ImVec2(a.x - b.x, a.y - b.y); }
inline ImVec2  operator*(const ImVec2& a, const ImVec2& b) { return ImVec2(a.x * b.x, a.y * b.y); }
inline ImVec2  operator/(const ImVec2& a, const ImVec2& b) { return ImVec2(a.x / b.x, a.y / b.y); }
inline ImVec2  operator-(const ImVec2& a) { return ImVec2(-a.x, -a.y); }
inline ImVec2& operator*=(ImVec2& a, float b) { a.x *= b; a.y *= b; return a; }
inline ImVec2& operator/=(ImVec2& a, float b) { a.x /= b; a.y /= b; return a; }
inline ImVec2& operator+=(ImVec2& a, const ImVec2& b) { a.x += b.x; a.y += b.y; return a; }
inline ImVec2& operator-=(ImVec2& a, const ImVec2& b) { a.x -= b.x; a.y -= b.y; return a; }
inline ImVec2& operator*=(ImVec2& a, const ImVec2& b) { a.x *= b.x; a.y *= b.y; return a; }
inline bool    operator==(const ImVec2& a, const ImVec2& b) { return a.x == b.x && a.y == b.y; }
inline bool    operator!=(const ImVec2& a, const ImVec2& b) { return a.x != b.x || a.y != b.y; }
inline ImVec4  operator+(const ImVec4& a, const ImVec4& b) { return ImVec4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline ImVec4  operator-(const ImVec4& a, const ImVec4& b) { return ImVec4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
inline ImVec4  operator*(const ImVec4& a, const ImVec4& b) { return ImVec4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
inline bool    operator==(const ImVec4& a, const ImVec4& b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
inline ImVec2  ImMin(const ImVec2& a, const ImVec2& b) { return ImVec2(ImMin(a.x, b.x), ImMin(a.y, b.y)); }
inline ImVec2  ImMax(const ImVec2& a, const ImVec2& b) { return ImVec2(ImMax(a.x, b.x), ImMax(a.y, b.y)); }
inline ImVec2  ImClamp(const ImVec2& v, const ImVec2& low, const ImVec2& high) { return ImMin(ImMax(v, low), high); }
inline ImVec2  ImTrunc(const ImVec2& v) { return ImVec2(ImTrunc(v.x), ImTrunc(v.y)); }
inline ImVec2  ImFloor(const ImVec2& v) { return ImVec2(ImFloor(v.x), ImFloor(v.y)); }
inline ImVec2  ImLerp(const ImVec2& a, const ImVec2& b, float t) { return a + (b - a) * t; }
inline ImVec2  ImLerp(const ImVec2& a, const ImVec2& b, const ImVec2& t) { return a + (b - a) * t; }
inline ImVec4  ImLerp(const ImVec4& a, const ImVec4& b, float t) { return ImVec4(ImLerp(a.x, b.x, t), ImLerp(a.y, b.y, t), ImLerp(a.z, b.z, t), ImLerp(a.w, b.w, t)); }
inline float   ImLengthSqr(const ImVec2& a) { return a.x * a.x + a.y * a.y; }
inline float   ImDot(const ImVec2& a, const ImVec2& b) { return a.x * b.x + a.y * b.y; }

struct ImRect
{
    ImVec2 Min, Max;
    constexpr ImRect() {}
    constexpr ImRect(const ImVec2& min, const ImVec2& max) : Min(min), Max(max) {}
    constexpr ImRect(const ImVec4& v) : Min(v.x, v.y), Max(v.z, v.w) {}
    constexpr ImRect(float x1, float y1, float x2, float y2) : Min(x1, y1), Max(x2, y2) {}
    ImVec2 GetCenter() const { return ImVec2((Min.x + Max.x) * 0.5f, (Min.y + Max.y) * 0.5f); }
    ImVec2 GetSize() const { return Max - Min; }
    float  GetWidth() const { return Max.x - Min.x; }
    float  GetHeight() const { return Max.y - Min.y; }
    float  GetArea() const { return GetWidth() * GetHeight(); }
    ImVec2 GetTL() const { return Min; }
    ImVec2 GetTR() const { return ImVec2(Max.x, Min.y); }
    ImVec2 GetBL() const { return ImVec2(Min.x, Max.y); }
    ImVec2 GetBR() const { return Max; }
    bool   Contains(const ImVec2& p) const { return p.x >= Min.x && p.y >= Min.y && p.x < Max.x && p.y < Max.y; }
    bool   Contains(const ImRect& r) const { return r.Min.x >= Min.x && r.Min.y >= Min.y && r.Max.x <= Max.x && r.Max.y <= Max.y; }
    bool   Overlaps(const ImRect& r) const { return r.Min.y < Max.y && r.Max.y > Min.y && r.Min.x < Max.x && r.Max.x > Min.x; }
    void   Add(const ImVec2& p) { Min = ImMin(Min, p); Max = ImMax(Max, p); }
    void   Add(const ImRect& r) { Min = ImMin(Min, r.Min); Max = ImMax(Max, r.Max); }
    void   Expand(float a) { Expand(ImVec2(a, a)); }
    void   Expand(const ImVec2& a) { Min -= a; Max += a; }
    void   Translate(const ImVec2& d) { Min += d; Max += d; }
    void   ClipWith(const ImRect& r) { Min = ImMax(Min, r.Min); Max = ImMin(Max, r.Max); }         // can turn inside out
    void   ClipWithFull(const ImRect& r) { Min = ImClamp(Min, r.Min, r.Max); Max = ImClamp(Max, r.Min, r.Max); }
    bool   IsInverted() const { return Min.x > Max.x || Min.y > Max.y; }
    ImVec4 ToVec4() const { return ImVec4(Min.x, Min.y, Max.x, Max.y); }
};

ImGuiID     ImHashData(const void* data, size_t size, ImGuiID seed = 0);
ImGuiID     ImHashStr(const char* text, size_t size = 0, ImGuiID seed = 0);   // begins again at ###
int         ImTextCharFromUtf8(unsigned int* out, const char* text, const char* end);
const char* ImTextCharToUtf8(char out[5], unsigned int c);
int         ImTextCountUtf8BytesFromChar(unsigned int c);
const char* ImTextFindPreviousUtf8Codepoint(const char* begin, const char* at);
int         ImFormatString(char* buf, size_t size, const char* fmt, ...) IM_FMTARGS(3);
int         ImFormatStringV(char* buf, size_t size, const char* fmt, va_list args) IM_FMTLIST(3);
void        ImStrncpy(char* to, const char* from, size_t size);
inline bool ImCharIsBlankA(char c) { return c == ' ' || c == '\t'; }
inline bool ImCharIsBlankW(unsigned int c) { return c == ' ' || c == '\t' || c == 0x3000; }

//------------------------------------------------------- memory

namespace ImGui
{
    void* MemAlloc(size_t size);
    void  MemFree(void* p);
}
struct ImNewWrapper {};
inline void* operator new(size_t, ImNewWrapper, void* p) { return p; }
inline void  operator delete(void*, ImNewWrapper, void*) {}
inline void* IM_ALLOC(size_t size) { return ImGui::MemAlloc(size); }
inline void IM_FREE(void* p) { ImGui::MemFree(p); }
template <typename T, typename... A> T* IM_NEW(A&&... a) { return new (ImNewWrapper(), ImGui::MemAlloc(sizeof(T))) T((A&&)a...); }
template <typename T> void IM_DELETE(T* p) { if (p) { p->~T(); ImGui::MemFree(p); } }

// a growing array that moves its elements as bytes
template <typename T> struct ImVector
{
    int Size = 0, Capacity = 0;
    T*  Data = NULL;
    typedef T value_type;
    typedef T* iterator;
    typedef const T* const_iterator;

    ImVector() {}
    ImVector(const ImVector& other) { operator=(other); }
    ImVector& operator=(const ImVector& other) { clear(); resize(other.Size); if (other.Data) memcpy((void*)Data, other.Data, (size_t)Size * sizeof(T)); return *this; }
    ~ImVector() { if (Data) IM_FREE(Data); }
    void     clear() { if (Data) { Size = Capacity = 0; IM_FREE(Data); Data = NULL; } }
    void     clear_delete() { for (int i = 0; i < Size; i++) IM_DELETE(Data[i]); clear(); }
    void     clear_destruct() { for (int i = 0; i < Size; i++) Data[i].~T(); clear(); }
    bool     empty() const { return Size == 0; }
    int      size() const { return Size; }
    int      size_in_bytes() const { return Size * (int)sizeof(T); }
    T&       operator[](int i) { return Data[i]; }
    const T& operator[](int i) const { return Data[i]; }
    T*       begin() { return Data; }
    const T* begin() const { return Data; }
    T*       end() { return Data + Size; }
    const T* end() const { return Data + Size; }
    T&       front() { return Data[0]; }
    T&       back() { return Data[Size - 1]; }
    const T& back() const { return Data[Size - 1]; }
    void     swap(ImVector& o) { ImSwap(Size, o.Size); ImSwap(Capacity, o.Capacity); ImSwap(Data, o.Data); }
    int      _grow_capacity(int n) const { const int c = Capacity ? Capacity + Capacity / 2 : 8; return c > n ? c : n; }
    void     resize(int n) { if (n > Capacity) reserve(_grow_capacity(n)); Size = n; }
    void     resize(int n, const T& v) { if (n > Capacity) reserve(_grow_capacity(n)); for (int i = Size; i < n; i++) memcpy((void*)&Data[i], &v, sizeof(v)); Size = n; }
    void     shrink(int n) { Size = n; }
    void     reserve(int n) { if (n <= Capacity) return; T* d = (T*)IM_ALLOC((size_t)n * sizeof(T)); if (Data) { memcpy((void*)d, Data, (size_t)Size * sizeof(T)); IM_FREE(Data); } Data = d; Capacity = n; }
    void     push_back(const T& v) { if (Size == Capacity) { T c = v; reserve(_grow_capacity(Size + 1)); memcpy((void*)&Data[Size], &c, sizeof(c)); } else memcpy((void*)&Data[Size], &v, sizeof(v)); Size++; }
    void     pop_back() { Size--; }
    void     push_front(const T& v) { insert(Data, v); }
    T*       erase(const T* it) { const ptrdiff_t at = it - Data; memmove((void*)(Data + at), Data + at + 1, ((size_t)Size - (size_t)at - 1) * sizeof(T)); Size--; return Data + at; }
    T*       insert(const T* it, const T& v) { const ptrdiff_t at = it - Data; T c = v; if (Size == Capacity) reserve(_grow_capacity(Size + 1)); if (at < Size) memmove((void*)(Data + at + 1), Data + at, ((size_t)Size - (size_t)at) * sizeof(T)); memcpy((void*)&Data[at], &c, sizeof(c)); Size++; return Data + at; }
    bool     contains(const T& v) const { return find_index(v) >= 0; }
    int      find_index(const T& v) const { for (int i = 0; i < Size; i++) if (Data[i] == v) return i; return -1; }
    bool     find_erase(const T& v) { const int i = find_index(v); if (i >= 0) erase(Data + i); return i >= 0; }
    int      index_from_ptr(const T* it) const { return (int)(it - Data); }
};

// small values kept per id
struct ImGuiStorage
{
    struct Pair { ImGuiID Key; union { int I; float F; void* P; }; };
    ImVector<Pair> Data;                         // sorted by key

    Pair*  Find(ImGuiID key) const;              // null when it was never set
    Pair*  Make(ImGuiID key, bool* added);
    void   Clear() { Data.clear(); }
    int    GetInt(ImGuiID key, int v = 0) const { Pair* p = Find(key); return p ? p->I : v; }
    bool   GetBool(ImGuiID key, bool v = false) const { return GetInt(key, v) != 0; }
    float  GetFloat(ImGuiID key, float v = 0.0f) const { Pair* p = Find(key); return p ? p->F : v; }
    void*  GetVoidPtr(ImGuiID key) const { Pair* p = Find(key); return p ? p->P : NULL; }
    void   SetInt(ImGuiID key, int v) { bool added; Make(key, &added)->I = v; }
    void   SetBool(ImGuiID key, bool v) { SetInt(key, v ? 1 : 0); }
    void   SetFloat(ImGuiID key, float v) { bool added; Make(key, &added)->F = v; }
    void   SetVoidPtr(ImGuiID key, void* v) { bool added; Make(key, &added)->P = v; }
    int*   GetIntRef(ImGuiID key, int v = 0) { bool added; Pair* p = Make(key, &added); if (added) p->I = v; return &p->I; }
    bool*  GetBoolRef(ImGuiID key, bool v = false) { return (bool*)GetIntRef(key, v ? 1 : 0); }
    float* GetFloatRef(ImGuiID key, float v = 0.0f) { bool added; Pair* p = Make(key, &added); if (added) p->F = v; return &p->F; }
    void** GetVoidPtrRef(ImGuiID key, void* v = NULL) { bool added; Pair* p = Make(key, &added); if (added) p->P = v; return &p->P; }
};

//======================================================= draw list
// What a gui window draws: a list of shapes, each one 64 bytes. The gpu makes four corners of every one and the shader
// (gui.vert, gui.frag) works out round corners and soft edges, so a rounded box costs as much as a letter.

enum ImDrawShapeKind_
{
    ImDrawShape_Box        = 0,       // p[0] to p[1], hard edges
    ImDrawShape_RoundBox   = 1,       // p[0] to p[1], p[2] = (radius, thickness; 0: filled). Bits 8-11: which corners are round
    ImDrawShape_Line       = 2,       // p[0], p[1]: both sides of its start, p[2], p[3]: of its end. uv = (their distance from the middle, half the thickness). col to col2
    ImDrawShape_Triangle   = 3,       // p[0..2], col, col2, col3. With a picture: p[3], uv.xy, uv.zw are where in it
    ImDrawShape_Image      = 4,       // p[0..3]: top left, top right, bottom left, bottom right. uv: from, to
    ImDrawShape_RoundImage = 5,       // as RoundBox, uv: from, to
    ImDrawShape_SoftSpot   = 6,       // p[0] to p[1], full in the middle and nothing at the edge
    ImDrawShape_KindMask   = 15,
    ImDrawShape_Textured   = 16,
    ImDrawShape_Letter     = 32,      // from the font atlas, uv in its pixels
    ImDrawShape_Grey       = 64,      // a letter without its colour fringes, for outlines
    ImDrawShape_Colored    = 128,     // a letter with its own colours
    ImDrawShape_Corners    = 8        // shift
};

struct ImDrawShape
{
    ImVec2  p[4];
    ImVec4  uv;
    ImU32   col, col2, col3, kind;
};

typedef void (*ImDrawCallback)(const ImDrawList* parent_list, const ImDrawCmd* cmd);
inline const ImDrawCallback ImDrawCallback_ResetRenderState = (ImDrawCallback)(intptr_t)-8;

// shapes with the same clipping and picture: one draw call
struct ImDrawCmd
{
    ImVec4          ClipRect;
    ImTextureID     TextureId;
    unsigned int    FirstShape;
    unsigned int    ElemCount;        // shapes
    ImDrawCallback  UserCallback;
    void*           UserCallbackData;

    ImDrawCmd() { memset(this, 0, sizeof(*this)); }
    inline ImTextureID GetTexID() const { return TextureId; }
};

struct ImDrawCmdHeader
{
    ImVec4          ClipRect;
    ImTextureID     TextureId;
};

struct ImDrawChannel
{
    ImVector<ImDrawCmd>         _CmdBuffer;
    ImVector<ImDrawShape>       _Shapes;
};

// layers drawn out of order: tables and columns
struct ImDrawListSplitter
{
    int                         _Current;
    int                         _Count;
    ImVector<ImDrawChannel>     _Channels;    // never shrinks

    inline ImDrawListSplitter()  { memset(this, 0, sizeof(*this)); }
    inline ~ImDrawListSplitter() { ClearFreeMemory(); }
    inline void                 Clear() { _Current = 0; _Count = 1; }
    void              ClearFreeMemory();
    void              Split(ImDrawList* draw_list, int count);
    void              Merge(ImDrawList* draw_list);
    void              SetCurrentChannel(ImDrawList* draw_list, int channel_idx);
};

enum ImDrawFlags_
{
    ImDrawFlags_None                        = 0,
    ImDrawFlags_Closed                      = 1 << 0,
    ImDrawFlags_RoundCornersTopLeft         = 1 << 4,
    ImDrawFlags_RoundCornersTopRight        = 1 << 5,
    ImDrawFlags_RoundCornersBottomLeft      = 1 << 6,
    ImDrawFlags_RoundCornersBottomRight     = 1 << 7,
    ImDrawFlags_RoundCornersNone            = 1 << 8,
    ImDrawFlags_RoundCornersTop             = ImDrawFlags_RoundCornersTopLeft | ImDrawFlags_RoundCornersTopRight,
    ImDrawFlags_RoundCornersBottom          = ImDrawFlags_RoundCornersBottomLeft | ImDrawFlags_RoundCornersBottomRight,
    ImDrawFlags_RoundCornersLeft            = ImDrawFlags_RoundCornersBottomLeft | ImDrawFlags_RoundCornersTopLeft,
    ImDrawFlags_RoundCornersRight           = ImDrawFlags_RoundCornersBottomRight | ImDrawFlags_RoundCornersTopRight,
    ImDrawFlags_RoundCornersAll             = ImDrawFlags_RoundCornersTop | ImDrawFlags_RoundCornersBottom,
    ImDrawFlags_RoundCornersDefault_        = ImDrawFlags_RoundCornersAll,
    ImDrawFlags_RoundCornersMask_           = ImDrawFlags_RoundCornersAll | ImDrawFlags_RoundCornersNone,
};

enum ImDrawListFlags_
{
    ImDrawListFlags_None                    = 0,
    ImDrawListFlags_AntiAliasedLines        = 1 << 0,
    ImDrawListFlags_AntiAliasedLinesUseTex  = 1 << 1,
    ImDrawListFlags_AntiAliasedFill         = 1 << 2,
    ImDrawListFlags_AllowVtxOffset          = 1 << 3,
};

struct ImDrawListSharedData
{
    ImFont*          Font;
    float            FontSize, FontScale, CurveTessellationTol, CircleSegmentMaxError;
    ImVec4           ClipRectFullscreen;
    ImDrawListFlags  InitialFlags;
    ImVector<ImVec2> TempBuffer;
    ImDrawListSharedData();
    void SetCircleTessellationMaxError(float max_error);
};

struct ImDrawList
{
    ImVector<ImDrawCmd>     CmdBuffer;
    ImVector<ImDrawShape>   Shapes;
    ImDrawListFlags         Flags;

    ImDrawListSharedData*   _Data;
    ImVector<ImVec2>        _Path;
    ImDrawCmdHeader         _CmdHeader;
    ImDrawListSplitter      _Splitter;
    ImVector<ImVec4>        _ClipRectStack;
    ImVector<ImTextureID>   _TextureIdStack;
    ImU32                   _LetterFlags;
    const char*             _OwnerName;

    ImDrawList(ImDrawListSharedData* shared_data) { memset((void*)this, 0, sizeof(*this)); _Data = shared_data; }
    ~ImDrawList() { _ClearFreeMemory(); }

    void  PushClipRect(const ImVec2& clip_rect_min, const ImVec2& clip_rect_max, bool intersect_with_current_clip_rect = false);
    void  PushClipRectFullScreen();
    void  PopClipRect();
    void  PushTextureID(ImTextureID texture_id);
    void  PopTextureID();
    inline ImVec2   GetClipRectMin() const { const ImVec4& cr = _ClipRectStack.back(); return ImVec2(cr.x, cr.y); }
    inline ImVec2   GetClipRectMax() const { const ImVec4& cr = _ClipRectStack.back(); return ImVec2(cr.z, cr.w); }

    // num_segments: 0 for smooth, under 12 gives a polygon
    void  AddLine(const ImVec2& p1, const ImVec2& p2, ImU32 col, float thickness = 1.0f);
    void  AddRect(const ImVec2& p_min, const ImVec2& p_max, ImU32 col, float rounding = 0.0f, ImDrawFlags flags = 0, float thickness = 1.0f);
    void  AddRectFilled(const ImVec2& p_min, const ImVec2& p_max, ImU32 col, float rounding = 0.0f, ImDrawFlags flags = 0);
    void  AddRectFilledMultiColor(const ImVec2& p_min, const ImVec2& p_max, ImU32 col_upr_left, ImU32 col_upr_right, ImU32 col_bot_right, ImU32 col_bot_left);
    void  AddQuad(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, ImU32 col, float thickness = 1.0f);
    void  AddQuadFilled(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, ImU32 col);
    void  AddTriangle(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col, float thickness = 1.0f);
    void  AddTriangleFilled(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col);
    void  AddTriangleFilledMultiColor(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col1, ImU32 col2, ImU32 col3); // hard edges
    void  AddCircle(const ImVec2& center, float radius, ImU32 col, int num_segments = 0, float thickness = 1.0f);
    void  AddCircleFilled(const ImVec2& center, float radius, ImU32 col, int num_segments = 0);
    void  AddSoftSpot(const ImVec2& center, const ImVec2& radius, ImU32 col);
    void  AddNgon(const ImVec2& center, float radius, ImU32 col, int num_segments, float thickness = 1.0f);
    void  AddNgonFilled(const ImVec2& center, float radius, ImU32 col, int num_segments);
    void  AddEllipse(const ImVec2& center, const ImVec2& radius, ImU32 col, float rot = 0.0f, int num_segments = 0, float thickness = 1.0f);
    void  AddEllipseFilled(const ImVec2& center, const ImVec2& radius, ImU32 col, float rot = 0.0f, int num_segments = 0);
    void  AddText(const ImVec2& pos, ImU32 col, const char* text_begin, const char* text_end = NULL);
    void  AddText(ImFont* font, float font_size, const ImVec2& pos, ImU32 col, const char* text_begin, const char* text_end = NULL, float wrap_width = 0.0f, const ImVec4* cpu_fine_clip_rect = NULL);
    void  AddBezierCubic(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, ImU32 col, float thickness, int num_segments = 0);
    void  AddBezierQuadratic(const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, ImU32 col, float thickness, int num_segments = 0);

    // filled ones are clockwise
    void  AddPolyline(const ImVec2* points, int num_points, ImU32 col, ImDrawFlags flags, float thickness);
    void  AddConvexPolyFilled(const ImVec2* points, int num_points, ImU32 col);
    void  AddConcavePolyFilled(const ImVec2* points, int num_points, ImU32 col);

    void  AddImage(ImTextureID user_texture_id, const ImVec2& p_min, const ImVec2& p_max, const ImVec2& uv_min = ImVec2(0, 0), const ImVec2& uv_max = ImVec2(1, 1), ImU32 col = IM_COL32_WHITE);
    void  AddImageQuad(ImTextureID user_texture_id, const ImVec2& p1, const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, const ImVec2& uv1 = ImVec2(0, 0), const ImVec2& uv2 = ImVec2(1, 0), const ImVec2& uv3 = ImVec2(1, 1), const ImVec2& uv4 = ImVec2(0, 1), ImU32 col = IM_COL32_WHITE);
    void  AddImageRounded(ImTextureID user_texture_id, const ImVec2& p_min, const ImVec2& p_max, const ImVec2& uv_min, const ImVec2& uv_max, ImU32 col, float rounding, ImDrawFlags flags = 0);

    inline    void  PathClear()                                                 { _Path.Size = 0; }
    inline    void  PathLineTo(const ImVec2& pos)                               { _Path.push_back(pos); }
    inline    void  PathLineToMergeDuplicate(const ImVec2& pos)                 { if (_Path.Size == 0 || memcmp(&_Path.Data[_Path.Size - 1], &pos, 8) != 0) _Path.push_back(pos); }
    inline    void  PathFillConvex(ImU32 col)                                   { AddConvexPolyFilled(_Path.Data, _Path.Size, col); _Path.Size = 0; }
    inline    void  PathFillConcave(ImU32 col)                                  { AddConcavePolyFilled(_Path.Data, _Path.Size, col); _Path.Size = 0; }
    inline    void  PathStroke(ImU32 col, ImDrawFlags flags = 0, float thickness = 1.0f) { AddPolyline(_Path.Data, _Path.Size, col, flags, thickness); _Path.Size = 0; }
    void  PathArcTo(const ImVec2& center, float radius, float a_min, float a_max, int num_segments = 0);
    void  PathArcToFast(const ImVec2& center, float radius, int a_min_of_12, int a_max_of_12);
    void  PathEllipticalArcTo(const ImVec2& center, const ImVec2& radius, float rot, float a_min, float a_max, int num_segments = 0);
    void  PathBezierCubicCurveTo(const ImVec2& p2, const ImVec2& p3, const ImVec2& p4, int num_segments = 0);
    void  PathBezierQuadraticCurveTo(const ImVec2& p2, const ImVec2& p3, int num_segments = 0);
    void  PathRect(const ImVec2& rect_min, const ImVec2& rect_max, float rounding = 0.0f, ImDrawFlags flags = 0);

    void  AddCallback(ImDrawCallback callback, void* userdata);
    void  AddDrawCmd();
    inline void     ChannelsSplit(int count)    { _Splitter.Split(this, count); }
    inline void     ChannelsMerge()             { _Splitter.Merge(this); }
    inline void     ChannelsSetCurrent(int n)   { _Splitter.SetCurrentChannel(this, n); }

    // the shape to fill in
    inline ImDrawShape* AddShape(ImU32 kind, ImU32 col)
    {
        if (Shapes.Size == Shapes.Capacity)
            Shapes.reserve(Shapes._grow_capacity(Shapes.Size + 1));
        ImDrawShape* s = &Shapes.Data[Shapes.Size++];
        s->col = col;
        s->kind = kind;
        CmdBuffer.Data[CmdBuffer.Size - 1].ElemCount++;
        return s;
    }
    inline void     AddImageShape(const ImVec2& a, const ImVec2& b, const ImVec4& uv, ImU32 col, ImU32 flags = 0)
    {
        ImDrawShape* s = AddShape(ImDrawShape_Image | ImDrawShape_Textured | flags, col);
        s->p[0] = a; s->p[1] = ImVec2(b.x, a.y); s->p[2] = ImVec2(a.x, b.y); s->p[3] = b;
        s->uv = uv;
    }
    // of the shapes from 'first' on
    void  FadeShapes(int first, float alpha);
    void  RotateShapes(int first, const ImVec2& pivot_in, float cos_a, float sin_a, const ImVec2& pivot_out); // lines, triangles, letters

    void  _ResetForNewFrame();
    void  _ClearFreeMemory();
    void  _PopUnusedDrawCmd();
    void  _TryMergeDrawCmds();
    void  _SetTextureID(ImTextureID texture_id);
    void  _OnChangedHeader();
    void  _FillPoly(const ImVec2* points, int num_points, ImU32 col, bool concave);
    int   _CalcCircleAutoSegmentCount(float radius) const;
};

struct ImDrawData
{
    bool                Valid;
    int                 CmdListsCount;
    int                 TotalShapes;
    ImVector<ImDrawList*> CmdLists;
    ImVec2              DisplayPos;
    ImVec2              DisplaySize;
    ImVec2              FramebufferScale;
    ImGuiViewport*      OwnerViewport;

    ImDrawData()    { Clear(); }
    void  Clear();
    void  AddDrawList(ImDrawList* draw_list);
};

//======================================================= font
// Letters. A font is a font file at one size; each letter is drawn into the shared picture (the atlas) when it is first
// needed, by the function the program gives (font_files.h).

struct ImFontGlyph
{
    ImU32   Codepoint;
    bool    Colored, Visible;
    float   AdvanceX;
    float   X0, Y0, X1, Y1;           // from the top left of the line
    float   U0, V0, U1, V1;           // in the atlas, in its pixels: it can grow and these stay
};

struct ImFont
{
    float                   FontSize;           // height of a line
    float                   Scale;
    float                   Ascent, Descent;    // from the line's top to the base line, from there down (below 0)
    float                   Density;            // real pixels per unit
    int                     Family;             // which files, the program's own number
    ImWchar                 Only;               // not 0: every character is drawn as this one (passwords)
    ImFont*                 OnlyFrom;
    ImFontAtlas*            ContainerAtlas;
    ImWchar                 EllipsisChar;
    short                   EllipsisCharCount;
    float                   EllipsisWidth, EllipsisCharStep;
    ImVector<ImFontGlyph>   Glyphs;
    ImU16*                  Pages[0x200];       // for each 256 characters, where they are in Glyphs, see Find

    ImFont()  { memset((void*)this, 0, sizeof(*this)); Scale = Density = 1.0f; EllipsisChar = 0x2026; EllipsisCharCount = 1; }
    ~ImFont() { Forget(); }

    // the glyph is good until the next call
    inline const ImFontGlyph* FindGlyph(ImWchar c)
    {
        if (Only)
            return OnlyFrom->FindGlyph(Only);
        const ImU16* page = c < 0x20000 ? Pages[c >> 8] : NULL;
        const int i = page ? page[c & 255] : 0;
        return i ? &Glyphs.Data[(i & 0x7FFF) - 1] : Load(c);
    }
    const ImFontGlyph* FindGlyphNoFallback(ImWchar c);     // null when no font has it
    float                   GetCharAdvance(ImWchar c)   { return FindGlyph(c)->AdvanceX; }
    bool                    IsLoaded() const            { return ContainerAtlas != NULL; }

    ImVec2        CalcTextSizeA(float size, float max_width, float wrap_width, const char* text_begin, const char* text_end = NULL, const char** remaining = NULL);
    const char*   CalcWordWrapPositionA(float scale, const char* text, const char* text_end, float wrap_width);
    void          RenderChar(ImDrawList* draw_list, float size, const ImVec2& pos, ImU32 col, ImWchar c);
    void          RenderText(ImDrawList* draw_list, float size, const ImVec2& pos, ImU32 col, const ImVec4& clip_rect, const char* text_begin, const char* text_end, float wrap_width = 0.0f, bool cpu_fine_clip = false);

    const ImFontGlyph* Load(ImWchar c);
    void          Forget();
};

// The picture all letters are in. As wide as ever, it gets taller; when it is as tall as a picture can be, all letters
// are forgotten and those still in use come back
struct ImFontAtlas
{
    enum { Width = 2048, MaxHeight = 8192 };

    ImTextureID             TexID;
    bool                    Locked;
    ImVector<ImFont*>       Fonts;
    ImU32*                  Pixels;
    int                     Height;
    int                     DirtyMinX, DirtyMinY, DirtyMaxX, DirtyMaxY;   // what the gpu does not have yet
    int                     Generation;         // of the letters: another one when all were forgotten
    bool                    Full;
    // fills in the glyph and its pixels, false when there is no such letter
    bool                    (*LoadGlyph)(ImFont* font, ImWchar c, ImFontGlyph* out);

    struct Row { int Y, Height, X; };
    ImVector<Row>           Rows;

    ImFontAtlas()  { memset((void*)this, 0, sizeof(*this)); }
    ~ImFontAtlas() { for (ImFont* font : Fonts) IM_DELETE(font); Fonts.clear(); IM_FREE(Pixels); }

    // room for a picture, null when full. A row is Width pixels
    ImU32*        Place(int width, int height, int* x, int* y);
    void          ForgetLetters();    // between frames
    void                    SetTexID(ImTextureID id) { TexID = id; }
    bool                    IsBuilt() const { return Fonts.Size > 0; }
};

//------------------------------------------------------- what the program sets and reads

struct ImGuiStyle
{
    float    Alpha = 1.0f, DisabledAlpha = 0.6f;
    ImVec2   WindowPadding = ImVec2(8, 8);
    float    WindowRounding = 0.0f, WindowBorderSize = 1.0f;
    ImVec2   WindowMinSize = ImVec2(32, 32), WindowTitleAlign = ImVec2(0.0f, 0.5f);
    ImGuiDir WindowMenuButtonPosition = ImGuiDir_Left;
    float    ChildRounding = 0.0f, ChildBorderSize = 1.0f, PopupRounding = 0.0f, PopupBorderSize = 1.0f;
    ImVec2   FramePadding = ImVec2(4, 3);
    float    FrameRounding = 0.0f, FrameBorderSize = 0.0f;
    ImVec2   ItemSpacing = ImVec2(8, 4), ItemInnerSpacing = ImVec2(4, 4), CellPadding = ImVec2(4, 2), TouchExtraPadding;
    float    IndentSpacing = 21.0f, ColumnsMinSpacing = 6.0f, ScrollbarSize = 14.0f, ScrollbarRounding = 9.0f;
    float    GrabMinSize = 12.0f, GrabRounding = 0.0f, LogSliderDeadzone = 4.0f;
    float    TabRounding = 4.0f, TabBorderSize = 0.0f, TabMinWidthForCloseButton = 0.0f, TabBarBorderSize = 1.0f, TabBarOverlineSize = 2.0f;
    float    TableAngledHeadersAngle = 35.0f * (IM_PI / 180.0f);
    ImVec2   TableAngledHeadersTextAlign = ImVec2(0.5f, 0.0f);
    ImGuiDir ColorButtonPosition = ImGuiDir_Right;
    ImVec2   ButtonTextAlign = ImVec2(0.5f, 0.5f), SelectableTextAlign;
    float    SeparatorTextBorderSize = 3.0f;
    ImVec2   SeparatorTextAlign = ImVec2(0.0f, 0.5f), SeparatorTextPadding = ImVec2(20, 3);
    ImVec2   DisplayWindowPadding = ImVec2(19, 19), DisplaySafeAreaPadding = ImVec2(3, 3);
    float    DockingSeparatorSize = 2.0f, MouseCursorScale = 1.0f;
    bool     AntiAliasedLines = true, AntiAliasedLinesUseTex = true, AntiAliasedFill = true;
    float    CurveTessellationTol = 1.25f, CircleTessellationMaxError = 0.3f;
    ImVec4   Colors[ImGuiCol_COUNT];
    float    HoverStationaryDelay = 0.15f, HoverDelayShort = 0.15f, HoverDelayNormal = 0.40f;
    ImGuiHoveredFlags HoverFlagsForTooltipMouse = ImGuiHoveredFlags_Stationary | ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled;
    ImGuiHoveredFlags HoverFlagsForTooltipNav = ImGuiHoveredFlags_NoSharedDelay | ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_AllowWhenDisabled;

    ImGuiStyle();
    void ScaleAllSizes(float times);
};

struct ImGuiIO
{
    ImGuiConfigFlags  ConfigFlags = 0;
    ImGuiBackendFlags BackendFlags = 0;
    ImVec2       DisplaySize = ImVec2(-1.0f, -1.0f), DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
    float        DeltaTime = 1.0f / 60.0f, IniSavingRate = 5.0f;
    const char*  IniFilename = "imgui.ini";      // window places, null: not kept
    const char*  LogFilename = NULL;
    void*        UserData = NULL;
    ImFontAtlas* Fonts = NULL;
    float        FontGlobalScale = 1.0f;
    bool         FontAllowUserScaling = false;
    ImFont*      FontDefault = NULL;
    bool         ConfigNavMoveSetMousePos = false, ConfigDockingWithShift = false;
    bool         MouseDrawCursor = false;
    bool         ConfigMacOSXBehaviors = false, ConfigInputTrickleEventQueue = true, ConfigInputTextCursorBlink = true;
    bool         ConfigInputTextEnterKeepActive = false, ConfigDragClickToInputText = false;
    bool         ConfigWindowsResizeFromEdges = true, ConfigWindowsMoveFromTitleBarOnly = false;
    bool         ConfigDebugHighlightIdConflicts = true, ConfigViewportsNoDefaultParent = false;
    float        MouseDoubleClickTime = 0.30f, MouseDoubleClickMaxDist = 6.0f, MouseDragThreshold = 6.0f;
    float        KeyRepeatDelay = 0.275f, KeyRepeatRate = 0.050f;
    const char*  BackendPlatformName = NULL;
    const char*  BackendRendererName = NULL;
    void*        BackendPlatformUserData = NULL;
    void*        BackendRendererUserData = NULL;

    // input, in the order it happened
    void AddKeyEvent(ImGuiKey key, bool down);
    void AddKeyAnalogEvent(ImGuiKey key, bool down, float) { AddKeyEvent(key, down); }
    void AddMousePosEvent(float x, float y);
    void AddMouseButtonEvent(int button, bool down);
    void AddMouseWheelEvent(float x, float y);
    void AddMouseSourceEvent(ImGuiMouseSource source);
    void AddFocusEvent(bool focused);
    void AddInputCharacter(unsigned int c);
    void AddInputCharactersUTF8(const char* text);
    void SetKeyEventNativeData(ImGuiKey, int, int, int = -1) {}
    void ClearEventsQueue();
    void ClearInputKeys();
    void ClearInputMouse();

    // what the program should leave to the gui
    bool   WantCaptureMouse = false, WantCaptureKeyboard = false, WantTextInput = false;
    bool   WantSetMousePos = false, WantSaveIniSettings = false, NavActive = false, NavVisible = false;
    float  Framerate = 0.0f;

    ImGuiContext* Ctx = NULL;
    ImVec2 MousePos = ImVec2(-FLT_MAX, -FLT_MAX), MousePosPrev = ImVec2(-FLT_MAX, -FLT_MAX), MouseDelta;
    bool   MouseDown[5] = {};
    float  MouseWheel = 0.0f, MouseWheelH = 0.0f;
    ImGuiMouseSource MouseSource = ImGuiMouseSource_Mouse;
    bool   KeyCtrl = false, KeyShift = false, KeyAlt = false, KeySuper = false;
    ImVec2 MouseClickedPos[5];
    double MouseClickedTime[5];
    bool   MouseClicked[5] = {}, MouseDoubleClicked[5] = {}, MouseReleased[5] = {};
    ImU16  MouseClickedCount[5] = {}, MouseClickedLastCount[5] = {};
    bool   MouseDownOwned[5] = {}, MouseDownOwnedUnlessPopupClose[5] = {};
    float  MouseDownDuration[5], MouseDownDurationPrev[5], MouseDragMaxDistanceSqr[5] = {};
    bool   AppFocusLost = false;
    ImVector<ImWchar> InputQueueCharacters;
    struct KeyData { bool Down = false; float DownDuration = -1.0f, DownDurationPrev = -1.0f; } KeysData[ImGuiKey_NamedKey_COUNT];

    ImGuiIO();
};

struct ImGuiPlatformImeData
{
    bool   WantVisible = false;
    ImVec2 InputPos;
    float  InputLineHeight = 0.0f;
};
struct ImGuiPlatformIO
{
    const char* (*Platform_GetClipboardTextFn)(ImGuiContext* ctx) = NULL;
    void        (*Platform_SetClipboardTextFn)(ImGuiContext* ctx, const char* text) = NULL;
    void*       Platform_ClipboardUserData = NULL;
    bool        (*Platform_OpenInShellFn)(ImGuiContext* ctx, const char* path) = NULL;
    void        (*Platform_SetImeDataFn)(ImGuiContext* ctx, ImGuiViewport* viewport, ImGuiPlatformImeData* data) = NULL;
    void*       Renderer_RenderState = NULL;
    ImVector<ImGuiViewport*> Viewports;
};

// the window of the system the gui is in
struct ImGuiViewport
{
    ImGuiID     ID = 0x11111111;
    ImGuiViewportFlags Flags = 0;
    ImVec2      Pos, Size, WorkPos, WorkSize;    // work: without the main menu bar
    float       DpiScale = 1.0f;
    ImDrawData* DrawData = NULL;
    void*       RendererUserData = NULL;
    void*       PlatformUserData = NULL;
    void*       PlatformHandle = NULL;
    void*       PlatformHandleRaw = NULL;
    ImVec2 GetCenter() const { return Pos + Size * 0.5f; }
    ImVec2 GetWorkCenter() const { return WorkPos + WorkSize * 0.5f; }
    ImRect GetMainRect() const { return ImRect(Pos, Pos + Size); }
    ImRect GetWorkRect() const { return ImRect(WorkPos, WorkPos + WorkSize); }
};

struct ImGuiWindowClass
{
    ImGuiID ClassId = 0;
    ImGuiID ParentViewportId = (ImGuiID)-1;
    ImGuiID FocusRouteParentWindowId = 0;
    ImGuiViewportFlags ViewportFlagsOverrideSet = 0, ViewportFlagsOverrideClear = 0;
    ImGuiTabItemFlags TabItemFlagsOverrideSet = 0;
    ImGuiDockNodeFlags DockNodeFlagsOverrideSet = 0;
    bool DockingAlwaysTabBar = false, DockingAllowUnclassed = true;
};

struct ImGuiPayload
{
    void*   Data = NULL;
    int     DataSize = 0;
    ImGuiID SourceId = 0, SourceParentId = 0;
    int     DataFrameCount = -1;
    char    DataType[32 + 1] = {};
    bool    Preview = false, Delivery = false;
    bool    IsDataType(const char* type) const { return DataFrameCount != -1 && strcmp(type, DataType) == 0; }
    bool    IsPreview() const { return Preview; }
    bool    IsDelivery() const { return Delivery; }
    void    Clear() { *this = ImGuiPayload(); }
};

struct ImGuiInputTextCallbackData
{
    ImGuiContext*       Ctx = NULL;
    ImGuiInputTextFlags EventFlag = 0, Flags = 0;
    void*               UserData = NULL;
    ImWchar             EventChar = 0;
    ImGuiKey            EventKey = ImGuiKey_None;
    char*               Buf = NULL;
    int                 BufTextLen = 0, BufSize = 0;
    bool                BufDirty = false;
    int                 CursorPos = 0, SelectionStart = 0, SelectionEnd = 0;
    void DeleteChars(int pos, int count);
    void InsertChars(int pos, const char* text, const char* text_end = NULL);
    void SelectAll() { SelectionStart = 0; SelectionEnd = BufTextLen; }
    void ClearSelection() { SelectionStart = SelectionEnd = BufTextLen; }
    bool HasSelection() const { return SelectionStart != SelectionEnd; }
};

// goes over only the rows of a long list that can be seen
struct ImGuiListClipper
{
    ImGuiContext* Ctx = NULL;
    int    DisplayStart = 0, DisplayEnd = 0, ItemsCount = -1;
    float  ItemsHeight = 0.0f, StartPosY = 0.0f;
    ~ImGuiListClipper() { End(); }
    void Begin(int items_count, float items_height = -1.0f);
    void End();
    bool Step();
    void IncludeItemByIndex(int i) { IncludeItemsByIndex(i, i + 1); }
    void IncludeItemsByIndex(int begin, int end);
    void SeekCursorForItem(int i);
private:
    ImVec2 Include = ImVec2(-1, -1);
    int    StepNo = 0;
    ImVec2 Ranges[4];
    int    RangeCount = 0, RangeNo = 0;
};

//------------------------------------------------------- inside

typedef ImU64 ImGuiKeyRoutes;
inline constexpr ImGuiID ImGuiKeyOwner_Any = 0, ImGuiKeyOwner_NoOwner = (ImGuiID)-1;

struct ImGuiLastItemData
{
    ImGuiID              ID = 0;
    ImGuiItemFlags       ItemFlags = 0;
    ImGuiItemStatusFlags StatusFlags = 0;
    ImRect               Rect, NavRect, DisplayRect;
};
struct ImGuiPopupData
{
    ImGuiID      PopupId = 0;
    ImGuiWindow* Window = NULL;
    ImGuiWindow* RestoreNavWindow = NULL;
    int          OpenFrameCount = -1;
    ImGuiID      OpenParentId = 0;
    ImVec2       OpenPopupPos, OpenMousePos;
};
struct ImGuiMenuColumns
{
    ImU16 Offset[4], Widths[4], Next[4];
    ImU32 Total, NextTotal, Spacing;
    void  Update(float spacing, bool reappearing);
    void  Calc(bool update_offsets);
    float Declare(float icon, float label, float shortcut, float mark);
};
struct ImGuiOldColumns;

// what is being laid out in a window this frame
struct ImGuiWindowTempData
{
    ImVec2  CursorPos, CursorPosPrevLine, CursorStartPos, CursorMaxPos, IdealMaxPos;
    ImVec2  CurrLineSize, PrevLineSize;
    float   CurrLineTextBaseOffset, PrevLineTextBaseOffset;
    bool    IsSameLine, IsSetPos;
    float   Indent, ColumnsOffset, GroupOffset;
    bool    MenuLayer, MenuBarAppending, Horizontal;
    ImVec2  MenuBarOffset;
    ImGuiMenuColumns MenuColumns;
    int     TreeDepth;
    ImGuiStorage*          StateStorage;
    ImVector<ImGuiWindow*> ChildWindows;
    ImGuiOldColumns*       CurrentColumns;
    bool    HasNavItems;
    float   ItemWidth, TextWrapPos;
    ImVector<float>        ItemWidthStack, TextWrapPosStack;
};

struct ImGuiWindow
{
    ImGuiContext*    Ctx;
    char*            Name;
    ImGuiID          ID, ChildId = 0, MoveId, TabId, PopupId = 0;
    ImGuiWindowFlags Flags = 0;
    ImGuiChildFlags  ChildFlags = 0;
    ImGuiWindowClass WindowClass;
    ImGuiViewport*   Viewport;
    ImVec2           Pos, Size, SizeFull, ContentSize, ContentSizeIdeal, WindowPadding;
    float            WindowRounding = 0.0f, WindowBorderSize = 0.0f, TitleBarHeight = 0.0f, MenuBarHeight = 0.0f;
    float            DecoTop = 0.0f, DecoRight = 0.0f, DecoBottom = 0.0f;     // title and menu bar, scrollbars
    float            FrozenX = 0.0f, FrozenY = 0.0f;       // a table's frozen columns and rows cover this much
    ImVec2           Scroll, ScrollMax, ScrollTarget = ImVec2(FLT_MAX, FLT_MAX), ScrollTargetCenterRatio = ImVec2(0.5f, 0.5f), ScrollTargetSnap, ScrollbarSizes;
    bool             ScrollbarX = false, ScrollbarY = false;
    bool             Active = false, WasActive = false, WriteAccessed = false, Collapsed = false, WantCollapseToggle = false;
    bool             SkipItems = false, Appearing = false, Hidden = false, HasCloseButton = false;
    signed char      ResizeBorderHovered = -1, ResizeBorderHeld = -1;
    int              BeginCount = 0, FocusOrder = -1;
    int              AutoFitFramesX = -1, AutoFitFramesY = -1;
    bool             AutoFitOnlyGrows = false;
    ImGuiDir         AutoPosLastDirection = ImGuiDir_None;
    int              HiddenFramesCanSkipItems = 0, HiddenFramesCannotSkipItems = 0;
    int              PosConds, SizeConds, CollapsedConds;  // the ImGuiCond_ that may still set it
    ImVec2           PivotPos = ImVec2(FLT_MAX, FLT_MAX), Pivot;
    ImVector<ImGuiID> IDStack;
    ImGuiWindowTempData DC;
    ImRect           OuterRectClipped, InnerRect, InnerClipRect, WorkRect, ParentWorkRect, ClipRect, ContentRegionRect;
    int              LastFrameActive = -1, LastFrameJustFocused = -1;
    float            ItemWidthDefault = 0.0f, FontWindowScale = 1.0f;
    ImGuiStorage     StateStorage;
    ImVector<ImGuiOldColumns*> ColumnsStorage;
    ImDrawList*      DrawList;
    ImDrawList*      OwnDrawList;
    ImGuiWindow*     ParentWindow = NULL;
    ImGuiWindow*     ParentWindowInBeginStack = NULL;
    ImGuiWindow*     RootWindow;                 // of a child window. A docked window is its own
    ImGuiWindow*     RootWindowPopupTree;
    ImGuiWindow*     RootWindowDockTree;         // and through the dock's host
    ImGuiWindow*     RootWindowForTitleBarHighlight;
    ImGuiID          NavLastId = 0;
    ImGuiWindow*     NavLastChild = NULL;        // where the keyboard was, in it or its children
    ImVec2           ContentSizeExplicit;        // 0: what was drawn
    ImU32            ModalDimColor = 0;
    int              BeginOrder = 0;             // in this frame
    ImGuiDockNode*   DockNode = NULL;            // it is in this one
    ImGuiDockNode*   DockNodeAsHost = NULL;      // it shows this one and all below
    ImGuiID          DockId = 0;
    short            DockOrder = -1;
    bool             DockIsActive = false, DockNodeIsVisible = false, DockTabIsVisible = false, DockTabWantClose = false;
    ImU32            DockTabColors[8] = {};
    ImRect           DockTabItemRect;

    ImGuiWindow(ImGuiContext* ctx, const char* name);
    ~ImGuiWindow();
    ImGuiID GetID(const char* text, const char* text_end = NULL);
    ImGuiID GetID(const void* p);
    ImGuiID GetID(int n);
    ImGuiID GetIDFromPos(const ImVec2& p);
    ImRect  Rect() const { return ImRect(Pos, Pos + Size); }
    float   CalcFontSize() const;
    ImRect  TitleBarRect() const { return ImRect(Pos, ImVec2(Pos.x + SizeFull.x, Pos.y + TitleBarHeight)); }
    ImRect  MenuBarRect() const { const float y = Pos.y + TitleBarHeight; return ImRect(Pos.x, y, Pos.x + SizeFull.x, y + MenuBarHeight); }
};

struct ImGuiTabItem
{
    ImGuiID           ID = 0;
    ImGuiTabItemFlags Flags = 0;
    ImGuiWindow*      Window = NULL;             // a docked one
    int               LastFrameVisible = -1, LastFrameSelected = -1;
    float             Offset = 0.0f, Width = 0.0f, ContentWidth = 0.0f, RequestedWidth = -1.0f;
    int               NameOffset = -1;
    short             BeginOrder = -1, IndexDuringLayout = -1;
    bool              WantClose = false;
};
struct ImGuiTabBar
{
    ImGuiWindow* Window = NULL;
    ImVector<ImGuiTabItem> Tabs;
    ImGuiTabBarFlags Flags = 0;
    ImGuiID ID = 0, SelectedTabId = 0, NextSelectedTabId = 0, VisibleTabId = 0, ReorderRequestTabId = 0;
    int     ReorderOffset = 0;
    int     CurrFrameVisible = -1, PrevFrameVisible = -1;
    ImRect  BarRect;
    float   CurrContentsHeight = 0.0f, PrevContentsHeight = 0.0f, WidthAllTabs = 0.0f, WidthAllTabsIdeal = 0.0f;
    float   ScrollAnim = 0.0f, ScrollTarget = 0.0f, Room = 0.0f, SeparatorMinX = 0.0f, SeparatorMaxX = 0.0f;
    int     BeginCount = 0, LastTabItemIdx = -1;
    bool    WantLayout = false, VisibleTabWasSubmitted = false, TabsAddedNew = false;
    ImVec2  FramePadding, BackupCursorPos;
    ImVector<char> TabsNames;
};

// a part of a dock space: split in two, or windows as tabs
struct ImGuiDockNode
{
    ImGuiID            ID;
    ImGuiDockNodeFlags SharedFlags = 0, LocalFlags = 0, MergedFlags = 0;
    ImGuiDockNode*     ParentNode = NULL;
    ImGuiDockNode*     ChildNodes[2] = {};
    ImVector<ImGuiWindow*> Windows;
    ImGuiTabBar*       TabBar = NULL;
    ImVec2             Pos, Size, SizeRef;
    ImGuiAxis          SplitAxis = ImGuiAxis_None;
    ImGuiWindowClass   WindowClass;
    ImGuiWindow*       HostWindow = NULL;
    ImGuiWindow*       VisibleWindow = NULL;
    ImGuiDockNode*     CentralNode = NULL;       // root only
    ImGuiID            SelectedTabId = 0, WantCloseTabId = 0;
    int                LastFrameAlive = -1, LastFrameActive = -1;
    bool               IsVisible = true, IsFocused = false, WantHiddenTabBarToggle = false, WantCloseAll = false;
    bool               PosFromWindow = false;    // a window being given its first tab bar

    explicit ImGuiDockNode(ImGuiID id) : ID(id) {}
    bool IsRootNode() const { return ParentNode == NULL; }
    bool IsDockSpace() const { return (MergedFlags & ImGuiDockNodeFlags_DockSpace) != 0; }
    bool IsFloatingNode() const { return ParentNode == NULL && !IsDockSpace(); }
    bool IsCentralNode() const { return (MergedFlags & ImGuiDockNodeFlags_CentralNode) != 0; }
    bool IsSplitNode() const { return ChildNodes[0] != NULL; }
    bool IsLeafNode() const { return ChildNodes[0] == NULL; }
    bool IsEmpty() const { return ChildNodes[0] == NULL && Windows.Size == 0; }
    bool IsHiddenTabBar() const { return (MergedFlags & ImGuiDockNodeFlags_HiddenTabBar) != 0; }
    bool IsNoTabBar() const { return (MergedFlags & ImGuiDockNodeFlags_NoTabBar) != 0; }
    ImRect Rect() const { return ImRect(Pos, Pos + Size); }
    ImGuiDockNode* Root() { ImGuiDockNode* n = this; while (n->ParentNode) n = n->ParentNode; return n; }
};

struct ImGuiInputEvent
{
    enum Type { MousePos, MouseWheel, MouseButton, MouseSource, Key, Char, Focus } Kind;
    float X = 0.0f, Y = 0.0f;
    int   Code = 0;
    bool  Down = false;
    ImGuiMouseSource Source = ImGuiMouseSource_Mouse;
};

struct ImGuiContext
{
    bool            Initialized = false;
    ImGuiIO         IO;
    ImGuiPlatformIO PlatformIO;
    ImGuiStyle      Style;
    ImFont*         Font = NULL;
    float           FontSize = 0.0f, FontBaseSize = 0.0f, FontScale = 1.0f;
    ImDrawListSharedData DrawListSharedData;
    double          Time = 0.0;
    int             FrameCount = 0, FrameCountEnded = -1, FrameCountRendered = -1;
    bool            WithinFrameScope = false;
    bool            TestEngineHookItems = false;
    ImVector<ImGuiInputEvent> InputEvents;
    ImGuiMouseSource EventMouseSource = ImGuiMouseSource_Mouse;

    // windows
    ImVector<ImGuiWindow*> Windows;              // as drawn, back to front
    ImVector<ImGuiWindow*> WindowsFocusOrder;    // root windows, last the focused one
    ImGuiStorage    WindowsById;
    struct StackItem { ImGuiWindow* Window; ImGuiLastItemData ParentItem; bool Reenabled; float DisabledAlpha; };
    ImVector<StackItem> CurrentWindowStack;
    ImGuiWindow*    CurrentWindow = NULL;
    ImGuiWindow*    HoveredWindow = NULL;
    ImGuiWindow*    HoveredWindowUnderMovingWindow = NULL;
    ImGuiWindow*    MovingWindow = NULL;
    ImGuiWindow*    WheelingWindow = NULL;
    ImVec2          WheelingWindowRefMousePos;
    float           WheelingWindowReleaseTimer = 0.0f;
    ImVec2          WindowResizeOffset;

    // items
    ImGuiID         HoveredId = 0, HoveredIdPreviousFrame = 0;
    int             HoveredIdPreviousFrameItemCount = 0;
    float           HoveredIdTimer = 0.0f;
    bool            HoveredIdAllowOverlap = false, HoveredIdIsDisabled = false;
    ImGuiID         ActiveId = 0, ActiveIdIsAlive = 0, ActiveIdPreviousFrame = 0;
    float           ActiveIdTimer = 0.0f;
    bool            ActiveIdIsJustActivated = false, ActiveIdAllowOverlap = false, ActiveIdHasBeenPressedBefore = false;
    bool            ActiveIdHasBeenEditedBefore = false, ActiveIdHasBeenEditedThisFrame = false, ActiveIdUsesArrows = false;
    ImVec2          ActiveIdClickOffset = ImVec2(-1, -1);
    ImGuiWindow*    ActiveIdWindow = NULL;
    ImGuiInputSource ActiveIdSource = ImGuiInputSource_None;
    int             ActiveIdMouseButton = -1;
    ImGuiID         DeactivatedId = 0;
    int             DeactivatedFrame = -1;
    bool            DeactivatedWasEdited = false, DeactivatedIsAlive = false;
    ImGuiID         LastActiveId = 0;
    float           LastActiveIdTimer = 0.0f;
    ImGuiItemFlags  CurrentItemFlags = ImGuiItemFlags_Default_;
    ImVector<ImGuiItemFlags> ItemFlagsStack;
    ImGuiLastItemData LastItemData;
    ImGuiID         FanConflictId = 0;           // two items with the same id, and where
    char            FanConflictWindow[128] = {};
    ImGuiID         KeyOwner[ImGuiKey_NamedKey_COUNT], KeyOwnerNext[ImGuiKey_NamedKey_COUNT];
    int             KeyMods = 0;                 // ImGuiMod_
    bool            ActiveIdNoClearOnFocusLoss = false;

    // set for the next item or window
    struct { bool HasWidth = false, HasOpen = false, OpenVal = false; float Width = 0.0f; ImGuiCond OpenCond = 0; } NextItemData;
    struct NextWindow
    {
        bool HasPos = false, HasSize = false, HasScroll = false, HasFocus = false, HasBgAlpha = false, HasClass = false, HasDock = false;
        bool HasConstraint = false, HasContentSize = false, HasCollapsed = false;
        ImGuiCond PosCond = 0, SizeCond = 0, DockCond = 0, CollapsedCond = 0;
        ImVec2 Pos, Pivot, Size, Scroll, MinSize, MaxSize, ContentSize, MenuBarOffset;
        bool Collapsed = false;
        ImGuiChildFlags ChildFlags = 0;
        float BgAlpha = 1.0f;
        ImGuiID DockId = 0;
        ImGuiWindowClass Class;
    } NextWindowData;

    // stacks
    struct ColorMod { ImGuiCol Col; ImVec4 Old; };
    struct StyleMod { int Var; ImVec2 Old; };
    struct GroupData { ImGuiID WindowID; ImVec2 CursorPos, CursorPosPrevLine, CursorMaxPos, CurrLineSize; float Indent, GroupOffset, CurrLineTextBaseOffset; bool IsSameLine, HoveredAlive, DeactivatedAlive; ImGuiID ActiveAlive; };
    ImVector<ColorMod>  ColorStack;
    ImVector<StyleMod>  StyleVarStack;
    ImVector<ImFont*>   FontStack;
    ImVector<GroupData> GroupStack;
    ImVector<ImGuiPopupData> OpenPopupStack, BeginPopupStack;
    int             DisabledStackSize = 0, BeginMenuDepth = 0, TooltipCount = 0;
    float           DisabledAlphaBackup = 0.0f;

    // keyboard: every item of the focused window's tree this frame, gone through at the beginning of the next
    struct NavItem { ImGuiID ID; ImRect Rect; ImGuiWindow* Window; ImGuiItemFlags Flags; bool Menu; };
    ImVector<NavItem> NavItems;
    ImGuiWindow*    NavWindow = NULL;
    ImGuiID         NavId = 0, NavActivateId = 0, NavActivateDownId = 0, NavActivatePressedId = 0, NavNextActivateId = 0;
    bool            NavActivateIsTyping = false, NavNextActivateIsTyping = false;       // to type in it: Tab, Enter
    bool            NavCursorVisible = false, NavDisableMouseHover = false, NavInitRequest = false;
    ImGuiInputSource NavInputSource = ImGuiInputSource_Keyboard;
    int             FocusNextItem = -1;          // counts down to the item to put the keyboard on
    ImGuiWindow*    FocusNextWindow = NULL;
    ImGuiID         NavJustMovedToId = 0, NavInitResultId = 0;
    bool            NavInitFromMove = false, NavInMenu = false;
    ImGuiWindow*    TooltipPreviousWindow = NULL;
    int             WindowsBegun = 0;
    ImVec2          MouseLastValidPos;
    ImRect          NavRect;                     // of NavId, in its window

    // drag and drop
    bool            DragDropActive = false, DragDropWithinSource = false, DragDropWithinTarget = false;
    ImGuiDragDropFlags DragDropSourceFlags = 0, DragDropAcceptFlags = 0;
    int             DragDropSourceFrameCount = -1, DragDropAcceptFrameCount = -1, DragDropMouseButton = -1;
    ImGuiPayload    DragDropPayload;
    ImRect          DragDropTargetRect, DragDropTargetClipRect;
    ImGuiID         DragDropTargetId = 0, DragDropAcceptIdCurr = 0, DragDropAcceptIdPrev = 0, DragDropHoldJustPressedId = 0;
    float           DragDropAcceptIdCurrRectSurface = 0.0f;
    ImVector<unsigned char> DragDropPayloadBuf;

    // widgets
    ImGuiTable*     CurrentTable = NULL;
    ImVector<ImGuiTable*> Tables, TableStack;
    ImGuiTabBar*    CurrentTabBar = NULL;
    ImVector<ImGuiTabBar*> TabBars, TabBarStack;
    ImGuiID         TempInputId = 0;
    ImGuiInputTextState* InputTextState = NULL;
    ImFont          InputTextPasswordFont;
    float           SliderGrabClickOffset = 0.0f, SliderCurrentAccum = 0.0f, DragCurrentAccum = 0.0f;
    bool            SliderCurrentAccumDirty = false, DragCurrentAccumDirty = false;
    float           ScrollbarClickDeltaToGrabCenter = 0.0f, DragSpeedDefaultRatio = 1.0f / 100.0f;
    ImGuiID         ColorEditCurrentID = 0, ColorEditSavedID = 0;
    float           ColorEditSavedHue = 0.0f, ColorEditSavedSat = 0.0f;
    ImU32           ColorEditSavedColor = 0;
    ImVec4          ColorPickerRef;
    ImGuiColorEditFlags ColorEditOptions = ImGuiColorEditFlags_DefaultOptions_;
    ImRect          ComboPreviewRect;
    ImVector<int>   MenusIdSubmittedThisFrame;

    // hovering for a while
    ImGuiID         HoverItemDelayId = 0, HoverItemDelayIdPreviousFrame = 0, HoverItemUnlockedStationaryId = 0, HoverWindowUnlockedStationaryId = 0;
    float           HoverItemDelayTimer = 0.0f, HoverItemDelayClearTimer = 0.0f, MouseStationaryTimer = 0.0f;

    // docking
    ImVector<ImGuiDockNode*> DockNodes;
    ImGuiID         DockSplitterMoving = 0;

    // drawing
    float           DimBgRatio = 0.0f;
    ImGuiMouseCursor MouseCursor = ImGuiMouseCursor_Arrow;
    ImGuiViewport   MainViewport;
    ImVec2          WorkInsetMin, WorkInsetMax, WorkInsetMinNext, WorkInsetMaxNext;     // taken by the main menu bar
    ImDrawList*     BackgroundDrawList = NULL;
    ImDrawList*     ForegroundDrawList = NULL;
    ImDrawData      DrawData;
    ImGuiPlatformImeData PlatformImeData, PlatformImeDataPrev;

    // the settings file
    bool            SettingsLoaded = false;
    float           SettingsDirtyTimer = 0.0f;

    int             WantTextInputNextFrame = -1;     // a text field sets 1
    int             WantCaptureMouseNextFrame = -1, WantCaptureKeyboardNextFrame = -1;
    float           FramerateTimes[60] = {};
    int             FramerateIndex = 0;
    ImVector<char>  TempBuffer;

    ImGuiContext(ImFontAtlas* atlas) { IO.Fonts = atlas; IO.Ctx = this; memset((void*)KeyOwner, 0xFF, sizeof(KeyOwner)); memset((void*)KeyOwnerNext, 0xFF, sizeof(KeyOwnerNext)); }
};
extern ImGuiContext* GImGui;
// the tests hear of every item here
extern void (*GTestItemAdd)(ImGuiID id, const ImRect& bb);
extern void (*GTestItemInfo)(ImGuiID id, const char* label);

struct ImGuiTableColumnSortSpecs { ImGuiID ColumnUserID = 0; ImS16 ColumnIndex = 0, SortOrder = 0; ImGuiSortDirection SortDirection = ImGuiSortDirection_None; };
struct ImGuiTableSortSpecs { const ImGuiTableColumnSortSpecs* Specs = NULL; int SpecsCount = 0; bool SpecsDirty = false; };
struct ImGuiDataTypeInfo { size_t Size; const char* Name; const char* PrintFmt; const char* ScanFmt; };

//======================================================= calls
// The calls.

namespace ImGui
{
    ImGuiContext* CreateContext(ImFontAtlas* shared_font_atlas = NULL);
    void DestroyContext(ImGuiContext* ctx = NULL);
    ImGuiContext* GetCurrentContext();
    void SetCurrentContext(ImGuiContext* ctx);
    ImGuiIO& GetIO();
    ImGuiPlatformIO& GetPlatformIO();
    ImGuiStyle& GetStyle();
    void NewFrame();
    void EndFrame();
    void Render();
    ImDrawData* GetDrawData();
    bool Begin(const char* name, bool* p_open = NULL, ImGuiWindowFlags flags = 0);
    void End();
    bool BeginChild(const char* str_id, const ImVec2& size = ImVec2(0, 0), ImGuiChildFlags child_flags = 0, ImGuiWindowFlags window_flags = 0);
    bool BeginChild(ImGuiID id, const ImVec2& size = ImVec2(0, 0), ImGuiChildFlags child_flags = 0, ImGuiWindowFlags window_flags = 0);
    void EndChild();
    bool IsWindowAppearing();
    bool IsWindowFocused(ImGuiFocusedFlags flags=0);
    bool IsWindowHovered(ImGuiHoveredFlags flags=0);
    ImDrawList* GetWindowDrawList();
    ImVec2 GetWindowPos();
    ImVec2 GetWindowSize();
    float GetWindowWidth();
    float GetWindowHeight();
    void SetNextWindowPos(const ImVec2& pos, ImGuiCond cond = 0, const ImVec2& pivot = ImVec2(0, 0));
    void SetNextWindowSize(const ImVec2& size, ImGuiCond cond = 0);
    void SetNextWindowFocus();
    void SetNextWindowScroll(const ImVec2& scroll);
    void SetNextWindowBgAlpha(float alpha);
    void SetWindowFocus();
    void SetWindowFontScale(float scale);
    void SetWindowFocus(const char* name);
    float GetScrollX();
    float GetScrollY();
    void SetScrollX(float scroll_x);
    void SetScrollY(float scroll_y);
    float GetScrollMaxY();
    void SetScrollHereY(float center_y_ratio = 0.5f);
    void PushFont(ImFont* font);
    void PopFont();
    void PushStyleColor(ImGuiCol idx, ImU32 col);
    void PushStyleColor(ImGuiCol idx, const ImVec4& col);
    void PopStyleColor(int count = 1);
    void PushStyleVar(ImGuiStyleVar idx, float val);
    void PushStyleVar(ImGuiStyleVar idx, const ImVec2& val);
    void PopStyleVar(int count = 1);
    void PushItemWidth(float item_width);
    void PopItemWidth();
    void SetNextItemWidth(float item_width);
    float CalcItemWidth();
    void PushTextWrapPos(float wrap_local_pos_x = 0.0f);
    void PopTextWrapPos();
    ImFont* GetFont();
    float GetFontSize();
    ImU32 GetColorU32(ImGuiCol idx, float alpha_mul = 1.0f);
    ImU32 GetColorU32(const ImVec4& col);
    ImU32 GetColorU32(ImU32 col, float alpha_mul = 1.0f);
    const ImVec4& GetStyleColorVec4(ImGuiCol idx);
    ImVec2 GetCursorScreenPos();
    void SetCursorScreenPos(const ImVec2& pos);
    ImVec2 GetContentRegionAvail();
    ImVec2 GetCursorPos();
    float GetCursorPosX();
    float GetCursorPosY();
    void SetCursorPos(const ImVec2& local_pos);
    void SetCursorPosX(float local_x);
    void SetCursorPosY(float local_y);
    ImVec2 GetCursorStartPos();
    void Separator();
    void SameLine(float offset_from_start_x=0.0f, float spacing=-1.0f);
    void NewLine();
    void Spacing();
    void Dummy(const ImVec2& size);
    void Indent(float indent_w = 0.0f);
    void Unindent(float indent_w = 0.0f);
    void BeginGroup();
    void EndGroup();
    void AlignTextToFramePadding();
    float GetTextLineHeight();
    float GetTextLineHeightWithSpacing();
    float GetFrameHeight();
    float GetFrameHeightWithSpacing();
    void PushID(const char* str_id);
    void PushID(const char* str_id_begin, const char* str_id_end);
    void PushID(const void* ptr_id);
    void PushID(int int_id);
    void PopID();
    ImGuiID GetID(const char* str_id);
    ImGuiID GetID(const char* str_id_begin, const char* str_id_end);
    ImGuiID GetID(const void* ptr_id);
    ImGuiID GetID(int int_id);
    void TextUnformatted(const char* text, const char* text_end = NULL);
    void Text(const char* fmt, ...) IM_FMTARGS(1);
    void TextColored(const ImVec4& col, const char* fmt, ...) IM_FMTARGS(2);
    void TextDisabled(const char* fmt, ...) IM_FMTARGS(1);
    bool Button(const char* label, const ImVec2& size = ImVec2(0, 0));
    bool InvisibleButton(const char* str_id, const ImVec2& size, ImGuiButtonFlags flags = 0);
    bool ArrowButton(const char* str_id, ImGuiDir dir);
    bool Checkbox(const char* label, bool* v);
    bool RadioButton(const char* label, bool active);
    bool RadioButton(const char* label, int* v, int v_button);
    void Image(ImTextureID user_texture_id, const ImVec2& image_size, const ImVec2& uv0 = ImVec2(0, 0), const ImVec2& uv1 = ImVec2(1, 1), const ImVec4& tint_col = ImVec4(1, 1, 1, 1), const ImVec4& border_col = ImVec4(0, 0, 0, 0));
    bool ImageButton(const char* str_id, ImTextureID user_texture_id, const ImVec2& image_size, const ImVec2& uv0 = ImVec2(0, 0), const ImVec2& uv1 = ImVec2(1, 1), const ImVec4& bg_col = ImVec4(0, 0, 0, 0), const ImVec4& tint_col = ImVec4(1, 1, 1, 1));
    bool BeginCombo(const char* label, const char* preview_value, ImGuiComboFlags flags = 0);
    void EndCombo();
    bool Combo(const char* label, int* current_item, const char* const items[], int items_count, int popup_max_height_in_items = -1);
    bool Combo(const char* label, int* current_item, const char* items_separated_by_zeros, int popup_max_height_in_items = -1);
    bool Combo(const char* label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int popup_max_height_in_items = -1);
    bool DragFloat(const char* label, float* v, float v_speed = 1.0f, float v_min = 0.0f, float v_max = 0.0f, const char* format = "%.3f", ImGuiSliderFlags flags = 0);
    bool DragFloat3(const char* label, float v[3], float v_speed = 1.0f, float v_min = 0.0f, float v_max = 0.0f, const char* format = "%.3f", ImGuiSliderFlags flags = 0);
    bool DragScalar(const char* label, ImGuiDataType data_type, void* p_data, float v_speed = 1.0f, const void* p_min = NULL, const void* p_max = NULL, const char* format = NULL, ImGuiSliderFlags flags = 0);
    bool DragScalarN(const char* label, ImGuiDataType data_type, void* p_data, int components, float v_speed = 1.0f, const void* p_min = NULL, const void* p_max = NULL, const char* format = NULL, ImGuiSliderFlags flags = 0);
    bool SliderFloat(const char* label, float* v, float v_min, float v_max, const char* format = "%.3f", ImGuiSliderFlags flags = 0);
    bool SliderScalar(const char* label, ImGuiDataType data_type, void* p_data, const void* p_min, const void* p_max, const char* format = NULL, ImGuiSliderFlags flags = 0);
    bool SliderScalarN(const char* label, ImGuiDataType data_type, void* p_data, int components, const void* p_min, const void* p_max, const char* format = NULL, ImGuiSliderFlags flags = 0);
    bool InputText(const char* label, char* buf, size_t buf_size, ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = NULL, void* user_data = NULL);
    bool InputTextMultiline(const char* label, char* buf, size_t buf_size, const ImVec2& size = ImVec2(0, 0), ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = NULL, void* user_data = NULL);
    bool InputFloat(const char* label, float* v, float step = 0.0f, float step_fast = 0.0f, const char* format = "%.3f", ImGuiInputTextFlags flags = 0);
    bool InputFloat2(const char* label, float v[2], const char* format = "%.3f", ImGuiInputTextFlags flags = 0);
    bool InputFloat3(const char* label, float v[3], const char* format = "%.3f", ImGuiInputTextFlags flags = 0);
    bool InputFloat4(const char* label, float v[4], const char* format = "%.3f", ImGuiInputTextFlags flags = 0);
    bool InputInt(const char* label, int* v, int step = 1, int step_fast = 100, ImGuiInputTextFlags flags = 0);
    bool InputInt2(const char* label, int v[2], ImGuiInputTextFlags flags = 0);
    bool InputInt3(const char* label, int v[3], ImGuiInputTextFlags flags = 0);
    bool InputInt4(const char* label, int v[4], ImGuiInputTextFlags flags = 0);
    bool ColorEdit3(const char* label, float col[3], ImGuiColorEditFlags flags = 0);
    bool ColorEdit4(const char* label, float col[4], ImGuiColorEditFlags flags = 0);
    bool TreeNode(const char* label);
    bool TreeNode(const char* str_id, const char* fmt, ...) IM_FMTARGS(2);
    bool TreeNode(const void* ptr_id, const char* fmt, ...) IM_FMTARGS(2);
    bool TreeNodeEx(const char* label, ImGuiTreeNodeFlags flags = 0);
    bool TreeNodeEx(const char* str_id, ImGuiTreeNodeFlags flags, const char* fmt, ...) IM_FMTARGS(3);
    bool TreeNodeEx(const void* ptr_id, ImGuiTreeNodeFlags flags, const char* fmt, ...) IM_FMTARGS(3);
    void TreePop();
    bool CollapsingHeader(const char* label, ImGuiTreeNodeFlags flags = 0);
    bool CollapsingHeader(const char* label, bool* p_visible, ImGuiTreeNodeFlags flags = 0);
    bool Selectable(const char* label, bool selected = false, ImGuiSelectableFlags flags = 0, const ImVec2& size = ImVec2(0, 0));
    bool Selectable(const char* label, bool* p_selected, ImGuiSelectableFlags flags = 0, const ImVec2& size = ImVec2(0, 0));
    bool ListBox(const char* label, int* current_item, const char* const items[], int items_count, int height_in_items = -1);
    bool ListBox(const char* label, int* current_item, const char* (*getter)(void* user_data, int idx), void* user_data, int items_count, int height_in_items = -1);
    bool BeginMenuBar();
    void EndMenuBar();
    bool BeginMainMenuBar();
    void EndMainMenuBar();
    bool BeginMenu(const char* label, bool enabled = true);
    void EndMenu();
    bool MenuItem(const char* label, const char* shortcut = NULL, bool selected = false, bool enabled = true);
    bool MenuItem(const char* label, const char* shortcut, bool* p_selected, bool enabled = true);
    bool BeginTooltip();
    void EndTooltip();
    bool BeginPopup(const char* str_id, ImGuiWindowFlags flags = 0);
    bool BeginPopupModal(const char* name, bool* p_open = NULL, ImGuiWindowFlags flags = 0);
    void EndPopup();
    void OpenPopup(const char* str_id, ImGuiPopupFlags popup_flags = 0);
    void OpenPopup(ImGuiID id, ImGuiPopupFlags popup_flags = 0);
    void CloseCurrentPopup();
    bool IsPopupOpen(const char* str_id, ImGuiPopupFlags flags = 0);
    bool BeginTable(const char* str_id, int columns, ImGuiTableFlags flags = 0, const ImVec2& outer_size = ImVec2(0.0f, 0.0f), float inner_width = 0.0f);
    void EndTable();
    void TableNextRow(ImGuiTableRowFlags row_flags = 0, float min_row_height = 0.0f);
    bool TableNextColumn();
    bool TableSetColumnIndex(int column_n);
    void TableSetupColumn(const char* label, ImGuiTableColumnFlags flags = 0, float init_width_or_weight = 0.0f, ImGuiID user_id = 0);
    void TableHeadersRow();
    int TableGetColumnIndex();
    void Columns(int count = 1, const char* id = NULL, bool borders = true);
    void NextColumn();
    float GetColumnWidth(int column_index = -1);
    void SetColumnWidth(int column_index, float width);
    bool BeginTabBar(const char* str_id, ImGuiTabBarFlags flags = 0);
    void EndTabBar();
    bool BeginTabItem(const char* label, bool* p_open = NULL, ImGuiTabItemFlags flags = 0);
    void EndTabItem();
    ImGuiID DockSpaceOverViewport(ImGuiID dockspace_id = 0, const ImGuiViewport* viewport = NULL, ImGuiDockNodeFlags flags = 0, const ImGuiWindowClass* window_class = NULL);
    void SetNextWindowClass(const ImGuiWindowClass* window_class);
    bool BeginDragDropSource(ImGuiDragDropFlags flags = 0);
    bool SetDragDropPayload(const char* type, const void* data, size_t sz, ImGuiCond cond = 0);
    void EndDragDropSource();
    bool BeginDragDropTarget();
    const ImGuiPayload* AcceptDragDropPayload(const char* type, ImGuiDragDropFlags flags = 0);
    void EndDragDropTarget();
    const ImGuiPayload* GetDragDropPayload();
    void BeginDisabled(bool disabled = true);
    void EndDisabled();
    void PushClipRect(const ImVec2& clip_rect_min, const ImVec2& clip_rect_max, bool intersect_with_current_clip_rect);
    void PopClipRect();
    void SetItemDefaultFocus();
    void SetKeyboardFocusHere(int offset = 0);
    bool IsItemHovered(ImGuiHoveredFlags flags = 0);
    bool IsItemActive();
    bool IsItemClicked(ImGuiMouseButton mouse_button = 0);
    bool IsItemVisible();
    bool IsItemEdited();
    bool IsItemDeactivatedAfterEdit();
    bool IsItemToggledOpen();
    bool IsAnyItemHovered();
    bool IsAnyItemActive();
    ImGuiID GetItemID();
    ImVec2 GetItemRectMin();
    ImVec2 GetItemRectMax();
    ImGuiViewport* GetMainViewport();
    ImDrawList* GetBackgroundDrawList(ImGuiViewport* viewport = NULL);
    ImDrawList* GetForegroundDrawList(ImGuiViewport* viewport = NULL);
    double GetTime();
    int GetFrameCount();
    ImGuiStorage* GetStateStorage();
    ImVec2 CalcTextSize(const char* text, const char* text_end = NULL, bool hide_text_after_double_hash = false, float wrap_width = -1.0f);
    ImVec4 ColorConvertU32ToFloat4(ImU32 in);
    ImU32 ColorConvertFloat4ToU32(const ImVec4& in);
    bool IsKeyDown(ImGuiKey key);
    bool IsKeyPressed(ImGuiKey key, bool repeat = true);
    bool IsMouseDown(ImGuiMouseButton button);
    bool IsMouseClicked(ImGuiMouseButton button, bool repeat = false);
    bool IsMouseDoubleClicked(ImGuiMouseButton button);
    bool IsMouseHoveringRect(const ImVec2& r_min, const ImVec2& r_max, bool clip = true);
    bool IsMousePosValid(const ImVec2* mouse_pos = NULL);
    ImVec2 GetMousePos();
    bool IsMouseDragging(ImGuiMouseButton button, float lock_threshold = -1.0f);
    ImVec2 GetMouseDragDelta(ImGuiMouseButton button = 0, float lock_threshold = -1.0f);
    void ResetMouseDragDelta(ImGuiMouseButton button = 0);
    ImGuiMouseCursor GetMouseCursor();
    void SetMouseCursor(ImGuiMouseCursor cursor_type);
    void SetNextFrameWantCaptureMouse(bool want_capture_mouse);
    const char* GetClipboardText();
    void SetClipboardText(const char* text);
    void SetAllocatorFunctions(ImGuiMemAllocFunc alloc_func, ImGuiMemFreeFunc free_func, void* user_data = NULL);
    void SetTextOutline(float thickness, ImU32 color);
    void SetTextSubpixel(bool enabled);
    void SetTextOutlineShadow(bool shadow);
    void SetSoftWidgets(bool soft);
    bool GetSoftWidgets();
    float SoftAnimate(ImGuiID id, float target, float speed = 14.0f);
    void SetAnimationSpeed(float times);
    float GetAnimationSpeed();
    void FadeInWindow(bool with_background = true);
    void SetNextSliderStops(const float* stops, int count);
    void PushTextOutlineOff();
    void PopTextOutlineOff();
    ImGuiViewport* FindViewportByPlatformHandle(void* platform_handle);
    ImVec2 GetContentRegionMax();
    ImVec2 GetWindowContentRegionMin();
    ImVec2 GetWindowContentRegionMax();

    // for own widgets
    inline ImGuiWindow* GetCurrentWindow() { ImGuiContext& g = *GImGui; g.CurrentWindow->WriteAccessed = true; return g.CurrentWindow; }
    ImGuiWindow* FindWindowByName(const char* name);
    void BringWindowToFocusFront(ImGuiWindow* window);
    void BringWindowToDisplayFront(ImGuiWindow* window);
    void SetScrollX(ImGuiWindow* window, float scroll_x);
    void SetScrollY(ImGuiWindow* window, float scroll_y);
    void ClearActiveID();
    void KeepAliveID(ImGuiID id);
    void MarkItemEdited(ImGuiID id);
    void PushOverrideID(ImGuiID id);
    void ItemSize(const ImVec2& size, float text_baseline_y = -1.0f);
    inline void ItemSize(const ImRect& bb, float text_baseline_y = -1.0f) { ItemSize(bb.GetSize(), text_baseline_y); }
    bool ItemAdd(const ImRect& bb, ImGuiID id, const ImRect* nav_bb = NULL, ImGuiItemFlags extra_flags = 0);
    bool ItemHoverable(const ImRect& bb, ImGuiID id, ImGuiItemFlags item_flags);
    void ClosePopupToLevel(int remaining, bool restore_focus_to_window_under_popup);
    bool IsPopupOpen(ImGuiID id, ImGuiPopupFlags popup_flags);
    void SetKeyOwner(ImGuiKey key, ImGuiID owner_id, ImGuiInputFlags flags = 0);
    bool IsKeyDown(ImGuiKey key, ImGuiID owner_id);
    bool IsKeyPressed(ImGuiKey key, ImGuiInputFlags flags, ImGuiID owner_id = 0);
    bool IsMouseDown(ImGuiMouseButton button, ImGuiID owner_id);
    bool IsMouseClicked(ImGuiMouseButton button, ImGuiInputFlags flags, ImGuiID owner_id = 0);
    bool IsMouseDoubleClicked(ImGuiMouseButton button, ImGuiID owner_id);
    bool IsDragDropActive();
    inline ImGuiTable* GetCurrentTable() { ImGuiContext& g = *GImGui; return g.CurrentTable; }
    void RenderFrame(ImVec2 p_min, ImVec2 p_max, ImU32 fill_col, bool borders = true, float rounding = 0.0f);
    const char* FindRenderedTextEnd(const char* text, const char* text_end = NULL);
    bool ButtonBehavior(const ImRect& bb, ImGuiID id, bool* out_hovered, bool* out_held, ImGuiButtonFlags flags = 0);
    const ImGuiDataTypeInfo* DataTypeGetInfo(ImGuiDataType data_type);
    int DataTypeFormatString(char* buf, int buf_size, ImGuiDataType data_type, const void* p_data, const char* format);
    inline bool TempInputIsActive(ImGuiID id) { ImGuiContext& g = *GImGui; return (g.ActiveId == id && g.TempInputId == id); }
}

//======================================================= the window
// The gui's input from a GLFW window: mouse, keys, letters, cursor, clipboard. Also in the browser (fan/web/engine/glfw_web.cpp)

void GuiGlfwInit(GLFWwindow* window);       // the callbacks already set are still called
void GuiGlfwShutdown();
void GuiGlfwNewFrame();                     // before ImGui::NewFrame

#if defined(FAN_WASM)
// Draws the gui with WebGPU (the browser)

void GuiWgpuCheck(WGPUDevice device);       // first
bool GuiWgpuHasSubpixelText();              // the browser can blend each colour by itself
void GuiWgpuInit(WGPUDevice device, WGPUTextureFormat target);
void GuiWgpuShutdown();
void GuiWgpuRender(ImDrawData* data, WGPURenderPassEncoder pass);
#endif

}

//======================================================= only for the core's own files

inline void GTestInfo(ImGuiID id, const char* label) { if (GImGui->TestEngineHookItems && GTestItemInfo) GTestItemInfo(id, label); }

inline constexpr float WindowsHoverPadding = 4.0f;

namespace ImGui
{
    //--- gui_core.cpp: windows
    void         SetCurrentWindow(ImGuiWindow* window);
    ImGuiWindow* FindWindowByID(ImGuiID id);
    void         FocusWindow(ImGuiWindow* window, ImGuiFocusRequestFlags flags = 0);      // null: none
    void         FocusTopMostWindowUnderOne(ImGuiWindow* under, ImGuiWindow* ignore);
    void         BringWindowToDisplayBack(ImGuiWindow* window);
    void         StartMouseMovingWindow(ImGuiWindow* window);
    void         SetWindowPos(ImGuiWindow* window, const ImVec2& pos, ImGuiCond cond = 0);
    void         SetWindowSize(ImGuiWindow* window, const ImVec2& size, ImGuiCond cond = 0);
    bool         IsWindowChildOf(ImGuiWindow* window, ImGuiWindow* parent, bool popups, bool docks);
    bool         IsWindowWithinBeginStackOf(ImGuiWindow* window, ImGuiWindow* parent);
    bool         IsWindowAbove(ImGuiWindow* above, ImGuiWindow* below);
    bool         IsWindowContentHoverable(ImGuiWindow* window, ImGuiHoveredFlags flags = 0);
    bool         BeginChildEx(const char* name, ImGuiID id, const ImVec2& size, ImGuiChildFlags child_flags, ImGuiWindowFlags flags);
    void         SetNextWindowSizeConstraints(const ImVec2& min, const ImVec2& max);
    void         SetNextWindowContentSize(const ImVec2& size);
    void         SetNextWindowCollapsed(bool collapsed, ImGuiCond cond = 0);
    void         SetNextWindowDockID(ImGuiID id, ImGuiCond cond = 0);
    ImU32        GetWindowBgColor(ImGuiWindow* window);
    ImGuiWindow* GetTopMostPopupModal();
    void         MarkIniSettingsDirty();
    void         RenderWindowTitleBar(ImGuiWindow* window, const ImRect& bar, const char* name, bool* p_open);  // its text and buttons
    //--- popups
    void         OpenPopupEx(ImGuiID id, ImGuiPopupFlags flags = 0);
    bool         BeginPopupEx(ImGuiID id, ImGuiWindowFlags flags);                        // name "##Popup_%08x"
    bool         BeginPopupMenuEx(ImGuiID id, const char* label, ImGuiWindowFlags flags); // name "%s###Menu_%02d", by depth
    void         ClosePopupsOverWindow(ImGuiWindow* window, bool restore_focus);
    ImVec2       FindBestWindowPosForPopupEx(const ImVec2& ref, const ImVec2& size, ImGuiDir* last_dir, const ImRect& outer, const ImRect& avoid, ImGuiPopupPositionPolicy policy);
    ImRect       GetPopupAllowedExtentRect(ImGuiWindow* window);
    ImVec2       CalcWindowNextAutoFitSize(ImGuiWindow* window);
    //--- layout
    void         ItemSizeKeep();                                                         // nothing drawn, the line stays
    ImVec2       CalcItemSize(ImVec2 size, float default_w, float default_h);
    float        CalcWrapWidthForPos(const ImVec2& pos, float wrap_pos_x);
    void         PushMultiItemsWidths(int components, float full_width);
    void         SeparatorEx(ImGuiSeparatorFlags flags, float thickness = 1.0f);
    void         SetScrollFromPosX(ImGuiWindow* window, float local_x, float center);
    void         SetScrollFromPosY(ImGuiWindow* window, float local_y, float center);
    void         ScrollToRect(ImGuiWindow* window, const ImRect& rect, ImGuiScrollFlags flags = 0);
    ImVec2       CalcNextScroll(ImGuiWindow* window);                                     // with the target taken in
    void         SetWindowClipRectBeforeSetChannel(ImGuiWindow* window, const ImRect& rect);
    //--- items
    void         SetActiveID(ImGuiID id, ImGuiWindow* window);
    void         SetHoveredID(ImGuiID id);
    ImGuiID      GetHoveredID();
    bool         IsClippedEx(const ImRect& bb, ImGuiID id);
    void         SetLastItemData(ImGuiID id, ImGuiItemFlags flags, ImGuiItemStatusFlags status, const ImRect& rect);
    void         PushItemFlag(ImGuiItemFlags flag, bool on);
    void         PopItemFlag();
    bool         IsItemFocused();
    bool         IsItemActivated();
    bool         IsItemDeactivated();
    void         SetTooltip(const char* fmt, ...) IM_FMTARGS(1);
    void         SetNextItemOpen(bool open, ImGuiCond cond = 0);
    void         SetItemKeyOwner(ImGuiKey key);
    //--- keyboard
    void         SetNavID(ImGuiID id, ImGuiWindow* window);                              // focus is on it now, not shown
    void         SetNavCursorVisible(bool visible);
    void         SetNavCursorVisibleAfterMove();
    void         RenderNavCursor(const ImRect& bb, ImGuiID id, ImGuiNavRenderCursorFlags flags = 0);
    bool         IsKeyChordPressed(ImGuiKeyChord chord, bool repeat = false);            // exactly those modifiers
    int          CalcTypematicRepeatAmount(float t0, float t1, float delay, float rate);
    bool         IsKeyReleased(ImGuiKey key);
    bool         IsMouseReleased(ImGuiMouseButton button);
    bool         IsMouseDragPastThreshold(ImGuiMouseButton button, float threshold = -1.0f);
    float        GetNavTweakPressedAmount(ImGuiAxis axis);                               // arrows on an active slider: -1, 0, 1 with repeat
    //--- drawing
    void         RenderText(ImVec2 pos, const char* text, const char* text_end = NULL, bool hide_after_hash = true);
    void         RenderTextWrapped(ImVec2 pos, const char* text, const char* text_end, float wrap_width);
    void         RenderTextClipped(const ImVec2& min, const ImVec2& max, const char* text, const char* text_end, const ImVec2* size_if_known, const ImVec2& align = ImVec2(0, 0), const ImRect* clip = NULL);
    void         RenderTextClippedEx(ImDrawList* list, const ImVec2& min, const ImVec2& max, const char* text, const char* text_end, const ImVec2* size_if_known, const ImVec2& align = ImVec2(0, 0), const ImRect* clip = NULL);
    void         RenderTextEllipsis(ImDrawList* list, const ImVec2& min, const ImVec2& max, float clip_max_x, float ellipsis_max_x, const char* text, const char* text_end, const ImVec2* size_if_known);
    void         RenderFrameBorder(ImVec2 min, ImVec2 max, float rounding = 0.0f);
    void         RenderColorRectWithAlphaCheckerboard(ImDrawList* list, ImVec2 min, ImVec2 max, ImU32 fill, float grid, ImVec2 grid_offset, float rounding = 0.0f, ImDrawFlags flags = 0);
    void         RenderArrow(ImDrawList* list, ImVec2 pos, ImU32 col, ImGuiDir dir, float scale = 1.0f);
    void         RenderBullet(ImDrawList* list, ImVec2 pos, ImU32 col);
    void         RenderCheckMark(ImDrawList* list, ImVec2 pos, ImU32 col, float size);
    void         RenderRectFilledRangeH(ImDrawList* list, const ImRect& rect, ImU32 col, float x_start, float x_end, float rounding);  // 0..1 of its width
    const char*  FormatTemp(const char** end, const char* fmt, va_list args);            // in g.TempBuffer
    void         AddDrawListToDrawDataEx(ImDrawData* data, ImVector<ImDrawList*>* out, ImDrawList* list);
    //--- drag and drop
    void         ClearDragDrop();
    bool         BeginDragDropTargetCustom(const ImRect& bb, ImGuiID id);
    //--- the settings file, the parts others keep in it
    struct SettingsPart { const char* Type; void (*Clear)(); void* (*Open)(const char* name); void (*Line)(void* entry, const char* line); void (*Write)(ImVector<char>* out); void (*Apply)(); };
    void         AddSettingsPart(const SettingsPart& part);                              // before the file is read: from *Startup below
    void         AppendF(ImVector<char>* out, const char* fmt, ...) IM_FMTARGS(2);       // no 0 at the end

    //--- gui_widgets.cpp
    void         TextEx(const char* text, const char* text_end = NULL, bool long_text = true);
    void         TextV(const char* fmt, va_list args) IM_FMTLIST(1);
    bool         ButtonEx(const char* label, const ImVec2& size = ImVec2(0, 0), ImGuiButtonFlags flags = 0);
    bool         ArrowButtonEx(const char* str_id, ImGuiDir dir, ImVec2 size, ImGuiButtonFlags flags = 0);
    bool         CloseButton(ImGuiID id, const ImVec2& pos);
    bool         CollapseButton(ImGuiID id, const ImVec2& pos, ImGuiDockNode* node);      // node: opens its menu, drags it out
    void         Scrollbar(ImGuiAxis axis);                                              // of the current window
    ImGuiID      GetWindowScrollbarID(ImGuiWindow* window, ImGuiAxis axis);
    bool         SplitterBehavior(const ImRect& bb, ImGuiID id, ImGuiAxis axis, float* size1, float* size2, float min_size1, float min_size2, float hover_extend = 0.0f, float hover_delay = 0.0f, ImU32 bg_col = 0);
    bool         SliderBehavior(const ImRect& bb, ImGuiID id, ImGuiDataType type, void* v, const void* min, const void* max, const char* format, ImGuiSliderFlags flags, ImRect* out_grab);
    bool         DragBehavior(ImGuiID id, ImGuiDataType type, void* v, float speed, const void* min, const void* max, const char* format, ImGuiSliderFlags flags);
    bool         TreeNodeBehavior(ImGuiID id, ImGuiTreeNodeFlags flags, const char* label, const char* label_end = NULL);
    void         TreePushOverrideID(ImGuiID id);
    int          DataTypeCompare(ImGuiDataType type, const void* a, const void* b);
    bool         DataTypeClamp(ImGuiDataType type, void* v, const void* min, const void* max);
    void         DataTypeApplyOp(ImGuiDataType type, int op, void* out, const void* a, const void* b);
    bool         DataTypeApplyFromText(const char* text, ImGuiDataType type, void* v, const char* format, void* v_when_empty = NULL);
    bool         MenuItemEx(const char* label, const char* icon, const char* shortcut = NULL, bool selected = false, bool enabled = true);
    void         ColorConvertRGBtoHSV(float r, float g, float b, float& h, float& s, float& v);
    void         ColorConvertHSVtoRGB(float h, float s, float v, float& r, float& g, float& b);
    //--- gui_tabs.cpp
    bool         BeginTabBarEx(ImGuiTabBar* bar, const ImRect& bb, ImGuiTabBarFlags flags);
    bool         TabItemEx(ImGuiTabBar* bar, const char* label, bool* p_open, ImGuiTabItemFlags flags, ImGuiWindow* docked_window);
    ImGuiTabItem* TabBarFindTabByID(ImGuiTabBar* bar, ImGuiID id);
    const char*  TabBarGetTabName(ImGuiTabBar* bar, ImGuiTabItem* tab);
    void         TabBarAddTab(ImGuiTabBar* bar, ImGuiTabItemFlags flags, ImGuiWindow* window);
    void         TabBarRemoveTab(ImGuiTabBar* bar, ImGuiID id);
    void         TabBarQueueReorderFromMousePos(ImGuiTabBar* bar, ImGuiTabItem* tab, ImVec2 mouse);
    ImVec2       TabItemCalcSize(const char* label, bool has_close_button_or_mark);
    void         TabItemBackground(ImDrawList* list, const ImRect& bb, ImGuiTabItemFlags flags, ImU32 col);
    //--- gui_edit.cpp
    bool         InputTextEx(const char* label, const char* hint, char* buf, int buf_size, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback = NULL, void* user_data = NULL);
    bool         InputScalar(const char* label, ImGuiDataType type, void* v, const void* step = NULL, const void* step_fast = NULL, const char* format = NULL, ImGuiInputTextFlags flags = 0);
    bool         InputScalarN(const char* label, ImGuiDataType type, void* v, int components, const void* step = NULL, const void* step_fast = NULL, const char* format = NULL, ImGuiInputTextFlags flags = 0);
    bool         TempInputScalar(const ImRect& bb, ImGuiID id, const char* label, ImGuiDataType type, void* v, const char* format, const void* min = NULL, const void* max = NULL); // a slider that is typed in
    void         EditShutdown();
    //--- gui_table.cpp
    void         TableStartup();
    void         TableShutdown();
    void         TableNewFrame();
    void         TablePushBackgroundChannel();                                           // to draw over all columns
    void         TablePopBackgroundChannel();
    void         PushColumnsBackground();
    void         PopColumnsBackground();
    ImGuiTable*  TableOfWindow(ImGuiWindow* window);                                    // the one its cells are drawn for, NULL: none
    void         ColumnsForget(ImGuiWindow* window);
    void         TableEndRow(ImGuiTable* table);                                         // of the current one when null and inside a row
    //--- gui_dock.cpp
    void         DockStartup();
    void         DockShutdown();
    void         DockNewFrame();                                                         // after input, before windows
    void         DockEndFrame();
    void         DockBeginWindow(ImGuiWindow* window, bool* p_open);                      // sets DockIsActive, DockTabIsVisible, Pos, Size, Flags
    bool         DockWantsOwnTabBar(ImGuiWindow* window);
    void         DockUndockRequested();                                                 // before the hovered window is looked for
    bool         DockWindowHole(ImGuiWindow* window, const ImVec2& pos);                // the empty middle that lets the mouse through
    void         RenderWindowOuterBorders(ImGuiWindow* window);
    extern void  (*DockRenameSaved)(ImGuiID from, ImGuiID to);                          // of windows not made yet. to 0: undocked
    extern int   (*DockCountSaved)(ImGuiID id);
    void         DockSetWindow(ImGuiWindow* window, ImGuiID dock_id, ImGuiCond cond);
    void         DockDragWindow(ImGuiWindow* window);                                    // it is being moved: from Begin
    void         DockDropTarget(ImGuiWindow* window);                                    // another one is being moved: from Begin
    void         StartMouseMovingWindowOrNode(ImGuiWindow* window, ImGuiDockNode* node, bool undock);
    ImGuiDockNode* DockFindNode(ImGuiID id);
}

// fan's soft look, see SetSoftWidgets
extern bool GSoftWidgets;

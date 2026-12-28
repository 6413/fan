module;

#if defined (FAN_WINDOW)

#include <fan/utils/utility.h>

#if defined(fan_compiler_gcc)
	#ifndef _GCC_MAX_ALIGN_T
		#define _GCC_MAX_ALIGN_T
	#endif
#endif


#endif

export module fan.window.input_common;

#if defined(FAN_GUI)
import fan.graphics.gui.core;
#endif

#if defined (FAN_WINDOW)

import std;

import fan.window.input;

export namespace fan {
  // a gamepad as an Xbox one reports it (XINPUT_GAMEPAD): sticks up and right are positive
  struct gamepad_state_t {
    enum button_e : std::uint16_t {
      up = 0x1, down = 0x2, left = 0x4, right = 0x8, start = 0x10, back = 0x20, left_stick = 0x40, right_stick = 0x80,
      left_shoulder = 0x100, right_shoulder = 0x200, guide = 0x400, a = 0x1000, b = 0x2000, x = 0x4000, y = 0x8000
    };
    std::uint16_t buttons = 0;
    std::uint8_t left_trigger = 0, right_trigger = 0;
    std::int16_t left_x = 0, left_y = 0, right_x = 0, right_y = 0;

    // more than sticks that don't rest quite in the middle
    bool is_used() const {
      auto moved = [](int v) { return v > 9000 || v < -9000; };
      return buttons || left_trigger > 40 || right_trigger > 40 || moved(left_x) || moved(left_y) || moved(right_x) || moved(right_y);
    }
  };
}

export namespace fan {
  namespace window {
    namespace input {
      std::uint16_t convert_scancode_to_fan(int key);

      std::uint16_t convert_fan_to_scancode(int key);

      #if defined(FAN_GUI)
      ImGuiKey to_imgui_key(int key);
      #endif
    }
  }
}

#endif
# fan's own gui: notes (2026-12-28)

ImGui, ImPlot, ImGuizmo's old copies and the text editor's old copy (`fan/imgui/`) are gone. Since the rewrite later that day the ImGui names
are gone too: `fan::graphics::gui::core`, snake_case, `fan::vec2`, `fan::color`, drawing calls like `add_text`. `gui::` is used as before.
How it was done and what is left: `C:\libs\gui_work\HANDOFF.md`. After a gui change build Linux and the browser too, and look at the page once.

## Where
- `fan/graphics/gui/core/`: the gui (`gui_core.ixx` is the interface), Vulkan (`gui_vulkan`), browser (`gui_wgpu.cpp`), windows/keys (`gui_glfw.cpp`), shaders (`make_shaders.sh` after changing `gui.vert`/`gui.frag`, and change the WGSL in `gui_wgpu.cpp` too)
- `fan/graphics/gui/`: `plot_impl` (graphs), `fonts_impl`, `gizmo`, `text_editor`, `dark_style_impl`
- Headers left: `core/gui_shaders.h` (generated), `fan/stb/stb_truetype.h` (letters in the browser), macro headers
- Backup of the old folder: `%TEMP%\bk4\imgui`, older steps in `bk`..`bk3`; also in git HEAD

## Checked
- Windows: all fan tests pass (six gui, 15 others), 18 pictures match the ImGui ones (0.00 % clearly different)
- Browser: ECPS page draws the same as the old page (menu, dialog, search), 240 frames/s, no errors
- Linux: ECPS builds with clang (not started)

## Not checked
- Emojis, Chinese letters, an atlas that grows; phones; ECPS in a real call; 3D projects by eye
- The three midi examples (not compiled). Examples with `fan/pch.h` did not compile before either: that file does not exist
- `stage_maker/maker.h` still names ImGui directly, nothing includes it

## Left out on purpose
Windows outside the main window, gamepad navigation, Ctrl+Tab window list, debug/demo windows, frozen table rows and columns,
angled headers, sorting data of tables (only the arrow), colour letters from SVG fonts

## Left to do
- Report only, before changing anything: compile time, exe size, bottlenecks in 2D, gui, audio, ideas for own code

## Speed (one run each, whole frame, median; an empty frame is 0.24 ms)
| | ImGui | own |
|---|---|---|
| 1 panel | 0.244 ms | 0.243 ms |
| 18 moving | 0.346 ms | 0.285 ms |
| 18 still | 0.322 ms | 0.278 ms |

## Compile time (compiler time added up, one run, /O2)
- ImGui itself 5.1 s -> own core 3.5 s; ImPlot 8.0 s -> `plot_impl.cpp`, not timed alone
- Source with headers: 83 800 -> 33 900 lines. ECPS page: 3614 -> 3504 KiB

## What is in ecps.exe (12.36 MB, code + constants, from a link map)
shaderc 2.7 MB, OpenSSL 1.6, FreeType 0.55, libwebp 0.45, C/C++ runtime 0.6, Opus 0.3, GLFW 0.2, libuv 0.07; the rest is ECPS and fan

# The page runs fan's own desktop engine (Vulkan on WebGPU)

A page is the desktop program, with the same code. State of 29 December 2026.

## How it works
- `fan/web/vulkan/vulkan_web.cpp`: the Vulkan calls fan uses, on top of the browser's WebGPU. Also shows the frames.
- `fan/web/vulkan/page.ixx`: `on_page` (run something on the page's own thread), `web_device`, `web_image_view`.
- `web/shaders.py`: makes the browser's shaders from `shaders/vulkan` with the Vulkan SDK's own tools. `web/build.py --engine`
  runs it. The SDK is needed (`VULKAN_SDK`, or `C:\VulkanSDK`), and `shaders/compile.sh` has to have run first.
- `FAN_GUI_WGPU` is only for small pages with just the gui.

## Done and tested in a hidden Chrome
- Shapes, pictures, lights, shadows, bloom, gui, coloured letter edges, settings menu: no errors, 165 fps (the demo's own limit).
- ECPS: connects, makes a channel, shares and watches a stream between two browsers, same colours as the released page.
- The browser accepts every translated shader. The small gui-only page builds and draws.
- Desktop: fan tests 25 of 25, Windows and Linux ECPS build.
- The browser's own engine copies and `web/example/pendulum.cpp` are deleted, the live demo is `double_pendulum.cpp`.

## The ECPS page (29 December 2026)
- Online on the Raspberry Pi since 29 December, from the sources of v1.3.33 and today's fan. No release was needed.
- Tested before that on a server of its own, two hidden Chromes: make a channel, share, join, watch. No errors, right colours.
  The same without the browser features the engine can use (`dual-source-blending`, `texture-formats-tier1/2`).
- Text was blurry with the display scaled to 125 or 150 %: letters fell between the screen's pixels. `copy_shapes`
  (`gui_draw.cpp`) moves them to whole ones, for both ways the gui is drawn. As sharp as the old page now, on the Pi too.
- The page flickered while its window was resized: the canvas was emptied before the next frame was ready. `open_canvas`
  (`vulkan_web.cpp`) changes its size right before a frame is drawn. 60 resizes: 59 empty moments before, 0 now. A stream
  that is watched plays on while resizing. On the Pi.
- The Pi has the page from before in `/opt/ecps/server/web_old_engine`. Back to it:
  `cd /opt/ecps/server && sudo mv web web_new_engine && sudo mv web_old_engine web`
- The Oracle server still has the old page. `ecps_gui/web` in git too: the next release builds and brings the new one.
- A font or background picture picked in the settings was gone after a reload: picked files were in `/tmp`, only their
  path was saved. They are in `/data/picked` now, and `web/saved.js` keeps those a .json of the program names. Tested with a
  reload: font, ClearType switch, background picture and theme colour come back, a file nothing names is not kept. On the Pi.
- Next: a real share with sound from a normal browser window, Firefox, a phone.

## Fatherload in the browser (29 December 2026, without sound), being worked on
Status, newest last. All of it is pushed: fan, BCOL and the game.
- Done: `--shaders` (web/shaders.py, web/build.py) and `--folder` (web/run.sh), instructions in web/README.md and fan_guide.md.
- Done: the game (Documents/GitHub/fatherload) is silent without `FAN_AUDIO`, its page options are the first line of
  dev/src/main.cpp, its tests are only in the test build.
- Done: BCOL says `std::cos` and so on, in the BCOL repo, third_party and WSL's copy. bcontainer needs `<cstdlib>` before it.
- Found: the game builds and runs as a page but the picture is black. Its sprite buffer is 208 MB, a page may have 128 MB:
  fan makes room for 16384 shapes for every picture and depth (`shaper_set_MaxMaxElementPerBlock`, shapes_types.ixx).
- Done: 1024 at a time on pages, and web/shell.html asks for the graphics card's own limits. The game draws right and can be
  played: driving, digging, gauges, smoke, light.
- Done: the pause menu, going on after a reload (tunnels, cargo, fuel), 165 fps (the game's own limit), no graphics errors.
  The page takes 860 MB of memory, 33 MB to download, most of it TexturePack.
- Done: the desktop test build, 12 of 12 tests passed.
- Next: sound (fan.audio needs a way to play in a page). Not tried: a visible browser window, Firefox, a phone, lava and
  the shops in the page. A fresh install gets BCOL's change from its own repo (7244/BCOL).
- Done: `Run in browser` in Visual Studio works with no file open too, it takes the project's own .cpp (web/run.sh).
- Done: after zooming the browser the game's picture was too small, viewports were in the page's units and not in pixels.
  `window_t::get_pixel_scale`, used where viewports are drawn (engine_functions.h), in the shadow overlay and set_material_lighting.
  Tested at 75, 100 and 150 %. Done: progress lines come at once, an unchanged program with shaders takes 2 s, not 30.
- Done: the desktop tests with this, fan 25 of 25, Fatherload 12 of 12.
- Done: `Run in browser` while an earlier window still serves the page: the second window waits until the browser is open, then
  closes after 5 s (web/serve.py). Before, it closed at once and may have taken the browser with it.
- Decided by the user: fan draws the loading screen, the page only the download (nothing of fan is there before that).
- Done: `loco_t::draw_loading(title, text, part)` draws one picture between the parts of loading, on the desktop too. It runs no
  events, physics, stages or callbacks. `texture_pack.open_compiled(name, [](f32_t part) {...})` tells how far it is. The
  game calls both in engine::open and main.cpp. web/shell.html has the same look and goes away at fan's first picture.
- Measured in the page: fan's first picture 0.1 s after the download, the bar follows the 35 big pictures of TexturePack.
  Drawn every 50 ms at most: each one waits for the screen's refresh.
- Done: desktop tests with this, fan 25 of 25, Fatherload 12 of 12, normal Fatherload build. How to use it: fan_guide.md,
  "loading screen". Not looked at: the loading screen in the desktop window, a visible browser.
  Pushed: fan and the game.
- ECPS step 1, the saved server list, is written and builds: Documents/ecps_notes.md.
- Build: `web\run.bat C:\Users\123\Documents\GitHub\fatherload\dev\src\main.cpp`

## Pages in general (29 December 2026)
- `web/run.bat` copies and links only what changed: 1 s for an unchanged program, about 2 s after an edit. The browser
  opens when the page answers.
- A page can't draw faster than the browser asks for frames (the screen's refresh rate). `set_vsync(false)` does nothing there.

## Changed on the desktop too
- `luminance.comp` (bloom's brightness) works without subgroups. How bloom looks there was not looked at.
- `universal_image_renderer.frag`: an rgba picture is no longer darkened by the scene's light, as video never was.
- Graph labels do not land on each other.

## Not done
- Not tried: Firefox and Safari (may lack `texture-formats-tier2`, then no bloom), a phone, blur, a real long share.
- Pages have no 3D. Physics works (`--physics`), whether it moves exactly as on the desktop was not compared. Reading pictures back from the graphics card was not tried.
- `build.py` does not notice changed compiler flags: delete the build folder then.

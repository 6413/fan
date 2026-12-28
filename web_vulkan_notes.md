# The page runs fan's own desktop engine (Vulkan on WebGPU)

A page is the desktop program, with the same code. State of 28 December 2026.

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
- Desktop: fan tests 22 of 22, Windows and Linux ECPS build.
- The browser's own engine copies and `web/example/pendulum.cpp` are deleted, the live demo is `double_pendulum.cpp`.

## Changed on the desktop too
- `luminance.comp` (bloom's brightness) works without subgroups. How bloom looks there was not looked at.
- `universal_image_renderer.frag`: an rgba picture is no longer darkened by the scene's light, as video never was.
- Graph labels do not land on each other.

## Not done
- Not tried: Firefox and Safari (may lack `texture-formats-tier2`, then no bloom), a phone, blur, a real long share.
- Pages have no 3D. Physics works (`--physics`), whether it moves exactly as on the desktop was not compared. Reading pictures back from the graphics card was not tried.
- `build.py` does not notice changed compiler flags: delete the build folder then.

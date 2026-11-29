# fan web (gui only)

Same `gui::` code runs natively (Vulkan, loco) and in the browser (WebGPU, `fan.web`).
With `-DFAN_WEB`, `import fan;` exports only `fan.web` + `fan.graphics.gui.base`, and `engine_t` is the web engine.

```sh
./web/setup.sh                                   # emsdk 4.0.1 + libc++ std module source, once
source third_party/fan/emsdk/emsdk_env.sh
python3 web/build.py --release                   # web/example/main.cpp -> build/web_release
python3 web/build.py path/to/app.cpp --release   # your app
cd build/web_release && python3 -m http.server   # needs a WebGPU browser
```

Release size of the example: wasm 623 KiB (257 KiB brotli), js 156 KiB (35 KiB), fonts 503 KiB (180 KiB).
Serve with brotli/gzip.

Notes
- emsdk is pinned to 4.0.1: newer emscripten removed `-sUSE_WEBGPU` (emdawnwebgpu port), which needs the imgui >= 1.92 wgpu backend.
- No C++ exceptions on web (emscripten default): `throw` aborts, catch blocks never run. This keeps `main`'s locals alive under `engine.loop`.
- No FreeType on web (stb_truetype): no color emoji. `.webp` decoding is stubbed (web/include/webp).
- `web/include` holds empty `vulkan/vulkan.h` and `GLFW/glfw3native.h` shims: the window modules include them but use nothing from them.

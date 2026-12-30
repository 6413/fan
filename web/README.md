# fan web

Two ways to build for the browser: a small page that is only gui (this part), and a whole program that uses the engine
(`--engine`, below).

Same `gui::` code runs natively (Vulkan, loco) and in the browser (WebGPU, `fan.web`).
With `-DFAN_WEB`, `import fan;` exports only `fan.web` + `fan.graphics.gui.base`, and `engine_t` is the web engine.

```sh
./web/setup.sh                                   # emsdk 4.0.1 + libc++ std module source, once
source third_party/fan/emsdk/emsdk_env.sh
python3 web/build.py --release                   # web/example/main.cpp -> build/web_release
python3 web/build.py path/to/app.cpp --release   # your app, --fast too when it calculates a lot
cd build/web_release && python3 -m http.server   # needs a WebGPU browser
```

Release size of the example: wasm 623 KiB (257 KiB brotli), js 156 KiB (35 KiB), fonts 503 KiB (180 KiB).
Serve with brotli/gzip.

The [live demo](https://6413.github.io/fan/) is `examples/graphics/2D/double_pendulum.cpp`, its built page is in the branch `gh-pages`:

```
python3 web/build.py examples/graphics/2D/double_pendulum.cpp --engine --static --release --fast --title="fan live demo" \
  --data=icons@/data/icons --out=build/double_pendulum
```

Notes
- emsdk is pinned to 4.0.1: newer emscripten removed `-sUSE_WEBGPU` (emdawnwebgpu port), which fan's build still uses.
- No C++ exceptions on web (emscripten default): `throw` aborts, catch blocks never run. This keeps `main`'s locals alive under `engine.loop`.
- No FreeType on web (stb_truetype): no color emoji. `.webp` decoding is stubbed (web/include/webp).
- `web/include` holds empty `vulkan/vulkan.h` and `GLFW/glfw3native.h` shims: the window modules include them but use nothing from them.

## Video

`fan.web.video` decodes H.264, HEVC and AV1 with the browser's own decoder (WebCodecs, on the graphics card where the
browser can) into a texture the gui draws. `web/example/video.cpp` plays a file of packets.

## Network

`fan.event` and `fan.network` are the same code as on the desktop. A page can't open tcp or udp, so under them is
`fan/web/uv_web.cpp`: libuv for the browser, a WebSocket per connection or udp socket. On the server `fan.network.web_relay`
serves the page and passes those on to one server as ordinary tcp and udp. It only forwards: `fan.network.crypto` works
through it end to end.

```
web/openssl.sh                                                    # once, libcrypto for the web
python3 web/build.py web/example/network.cpp --network --out=build/network
web_relay build/network 8080                                      # examples/network/web_relay.cpp, then http://localhost:8080
```

- No servers in a page: listening, `poll` and processes are not there.
- `http::get` is the browser's fetch: another site's answer can be read only when that site allows it (CORS).
- One thread: `fan::event::thread_create` and `run_on_thread` run on the loop's next pass.
- Datagrams go in a WebSocket, so on a bad line they come late in order instead of getting lost.

## Sound

`fan.audio.stream` is the same code too: `live_player_t`, `live_mixer_t` and `microphone_capture_t` run over
`fan/web/audio_web.cpp`. Their callbacks run on a thread of their own, a slow frame doesn't interrupt the sound.
`loopback_capture_t` gives the sound of the screen being shared, when the person ticks it in the browser's dialog.

```
web/opus.sh                                                     # once
python3 web/build.py web/example/audio.cpp --network --audio --out=build/audio
web_relay build/audio 8080
```

- Browsers start sound after the first click or key on the page, and give microphones only over https or on localhost.
- `--audio` builds with threads (`--threads` alone does as well: `std::thread` works then). Browsers allow those only when
  the page is served with the headers for shared memory, `web_relay` sends them.

## Build and run in one step

`web\run.bat program.cpp` (Linux: `web/run.sh`) builds the program as a page with the whole engine and physics, serves it at
http://localhost:8123 and opens the browser. The first time compiles the engine, after that only what changed.
On Windows it builds in WSL, in a copy of fan at `~/webbuild/fan`, where the scripts in `web` (`setup.sh`, `openssl.sh`,
`opus.sh`, `box2d.sh`) have to have run once.

- Visual Studio: Tools > External Tools > Add. Title `Run in browser`, Command `C:\libs\fan\web\run.bat`, Arguments
  `"$(ItemPath)"`, Initial directory `$(SolutionDir)`. It runs the .cpp that is open. With another file of the program or
  none open it finds the .cpp with a `// web:` line in the folders above, else it runs the last one again. The desktop program is built as always.
- Pictures and other files the program reads go into a line in its .cpp: `// web: --data=images@/data/images --release --fast`.
  The working folder is `/data`. Without `--release --fast` it builds sooner, with them it runs faster.
- After changing one of fan's shaders run `shaders/compile.sh` first.
- A program that is not in fan's folder names its own with `--folder`, seen from the .cpp. The other folders are seen from
  there: `// web: --folder=../.. --data=maps@/data/maps --shaders=custom_shaders`.
- `--shaders=custom_shaders`: the program's own shaders. The build compiles and translates them, `shader_compile` finds them
  ready-made under the same name (`custom_shaders/sprite.frag`). Nothing else to run after changing one.

## A whole program (--engine)

`--engine` builds a program written for the desktop: `engine_t` with its threads, shapes, screen capture, video encoding
and decoding, file dialogs, clipboard and network, all under the names they have there. It is the desktop's engine, drawn with
its own Vulkan code: `fan/web/vulkan/vulkan_web.cpp` has the Vulkan calls fan uses, on top of WebGPU. Capture, codecs, files and
the window are the browser's, in `fan/web/engine`. The program itself needs no code for the browser (ECPS is built this way).

It needs the Vulkan SDK (`VULKAN_SDK`, or in `C:\VulkanSDK`), and `shaders/compile.sh` to have run: `web/shaders.py` makes the
browser's shaders from the same sources with the SDK's own tools, only what changed is made again. Bloom and blur need the
browser's `texture-formats-tier2`, without it leave them off.

2D physics is on with `--physics`: run `web/box2d.sh` once, it builds the desktop's version of Box2D for the browser.

```
python3 web/build.py app/*.cpp --engine --modules=app --include=app --title=app --out=build/app \
  --data=app/fonts@/data/fonts,app/images@/data/images --args=--server=127.0.0.1:43254
web_relay build/app 8080
```

- `main()` runs on a thread, only the browser's own objects live on the page's thread. Exceptions work.
- The working folder is `/data`. What the program writes there is kept by the browser and is there on the next visit; what
  came with the page (`--data`) is not kept, a new page brings new ones.
- `--args` are the program's arguments. What follows `#` in the page's address is one more, the last.
- Screens and cameras are picked in the browser's own dialog, right after a click. The page itself is https or localhost.
- `fan::can_start_programs` is false. `fan::open_with_system` opens links in a tab and downloads files.
- Not there: mp4 backgrounds, controlling the computer, hotkeys while another window is in front.

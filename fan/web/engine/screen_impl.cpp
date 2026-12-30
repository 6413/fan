module;

#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <webgpu/webgpu.h>
#include <vulkan/vulkan.h>

EM_JS_DEPS(fan_web_screen, "$UTF8ToString,$stringToNewUTF8");

// id: whose capture, so what comes in late from one that was closed is dropped
EM_JS(void, fan_web_js_capture_open, (int id, int camera, const char* device, int fps), {
  const all = Module.fanCaptures ??= {};
  const c = all[id] = {};
  const device_id = UTF8ToString(device);
  c.count = { came: 0, sent: 0, full: 0, slowest: 0, at: performance.now() };
  const hdr_here = matchMedia('(dynamic-range: high)');
  const alive = () => all[id] == c;
  const end = failed => { if (alive()) _fan_web_capture_ended(id, failed); };
  const picture = frame => {
    if (!alive()) {
      frame.close();
      return;
    }
    c.frame?.close();
    c.frame = frame; // corrected when it is sent, at the size it is sent in (fan_web_js_encode)
    ++c.count.came;
    if (!camera && !c.bright) {
      // Windows gives an HDR screen in 8 bit with 80 nits as white (fan_web_js_capture_light), and the picture doesn't
      // say so. A page only knows it of the screen it is on: that is kept by size, for when it is on another one than
      // the shared. One it never was on counts as the page's own. A tab is drawn by the browser itself and is right, and so is a window
      // shared by itself (measured: with the screen's own white). Only one that is in HDR itself, a game with Auto HDR, is
      // cut off like a screen, and nothing here tells it from the others
      const here = hdr_here.matches;
      const seen = frame.displayWidth + 'x' + frame.displayHeight + here;
      if (c.seen != seen) {
        c.seen = seen;
        let known = {};
        try {
          known = JSON.parse(localStorage.fanScreens || '{}');
          // with the page zoomed the screen's size comes out wrong
          if (Math.abs(innerWidth / outerWidth - 1) < 0.02) {
            known[Math.round(screen.width * devicePixelRatio) + 'x' + Math.round(screen.height * devicePixelRatio)] = here;
            localStorage.fanScreens = JSON.stringify(known);
          }
        } catch {}
        const surface = c.stream?.getVideoTracks()[0]?.getSettings().displaySurface;
        const near = (a, b) => Math.abs(a / b - 1) < 0.01;
        const same = surface == 'monitor' && Object.keys(known).find(k => near(frame.displayWidth, k.split('x')[0]) && near(frame.displayHeight, k.split('x')[1]));
        c.bright = navigator.userAgent.includes('Windows') && surface == 'monitor' && (same ? known[same] : here);
        c.hdr = here || c.bright;
      }
    }
    _fan_web_capture_frame(id, frame.displayWidth, frame.displayHeight, c.bright ? 2 : c.hdr ? 1 : 0);
  };
  c.again = () => c.frame && picture(c.frame.clone());
  // Chrome on Windows waits too long between two pictures of a screen: asked for 60 a second it brought 32, asked for 120
  // 56 (measured, a 4K screen). So it is asked for more, and what comes too early is left out here. The last one waits
  // for its turn: when the screen stands still after it, no other comes
  const asked = fps => !camera && navigator.userAgent.includes('Windows') && navigator.userAgent.includes('Chrome/') ? Math.max(fps, Math.min(fps * 2, 120)) : fps;
  let ask = asked(fps);
  // another framerate was picked while it is shared: it kept the one it was opened with
  c.pace = wanted => {
    if (wanted == fps || camera) return;
    fps = wanted;
    ask = asked(fps);
    c.stream?.getVideoTracks()[0]?.applyConstraints({ frameRate: { ideal: ask, max: ask } }).catch(() => {});
  };
  let due = 0, early = null, timer = 0;
  const came = frame => {
    early?.close();
    early = null;
    const now = performance.now();
    if (ask == fps || !alive() || now >= due - 2) {
      due = Math.max(due + 1000 / fps, now);
      picture(frame);
      return;
    }
    early = frame;
    timer ||= setTimeout(() => {
      timer = 0;
      const last = early;
      early = null;
      last && came(last);
    }, due - now);
  };
  const media = navigator.mediaDevices;
  if (!media || (!camera && !media.getDisplayMedia)) {
    setTimeout(() => end(1), 0);
    return;
  }
  (camera ? media.getUserMedia({ video: {
      deviceId: device_id ? { exact: device_id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: fps }
    } }) : media.getDisplayMedia({
      video: { frameRate: { ideal: ask, max: ask } }, systemAudio: 'include', surfaceSwitching: 'include',
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, restrictOwnAudio: true }
    })).then(async stream => {
    if (!alive()) {
      stream.getTracks().forEach(t => t.stop());
      return;
    }
    c.stream = stream;
    const track = stream.getVideoTracks()[0];
    track.onended = () => end(0);
    if (!camera) {
      Module.fanDisplay = stream;
      Module.fanDisplayChanged?.();
    }
    if (globalThis.MediaStreamTrackProcessor) {
      const reader = new MediaStreamTrackProcessor({ track }).readable.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        came(value);
      }
      return;
    }
    const video = c.video = document.createElement('video');
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    const next = () => {
      if (alive()) {
        video.videoWidth && came(new VideoFrame(video, { timestamp: performance.now() * 1000 }));
        video.requestVideoFrameCallback(next);
      }
    };
    video.requestVideoFrameCallback(next);
  }).catch(() => end(1));
});
EM_JS(void, fan_web_js_capture_close, (int id), {
  const c = Module.fanCaptures?.[id];
  if (!c) {
    return;
  }
  delete Module.fanCaptures[id];
  c.frame?.close();
  c.stream?.getTracks().forEach(t => { t.onended = null; t.stop(); });
  if (c.stream && Module.fanDisplay == c.stream) {
    Module.fanDisplay = null;
    Module.fanDisplayChanged?.();
  }
  if (c.encoder && c.encoder.state != 'closed') {
    c.encoder.close();
  }
});
// How bright the shared picture comes out. The browser asks the system for an 8 bit picture of an HDR screen too, and
// Windows makes 80 nits white in that (measured) while white on the screen is about 200: all of it comes out 2.5 times
// too bright, and what was over 80 nits is lost, all of it is the same white. Taking back the whole 2.5 left a hole between
// that white and the rest, and leaving the white full made it glare next to the dark (both tried). In a game's menu 2.5% of
// the picture was cut off, most of that not white at all on the screen: so all of it is lowered alike, a little less in the
// bright, and what was cut off ends at a light grey. A picture that came right is only changed by the setting
EM_JS(void, fan_web_js_capture_light, (int id, float light), {
  const c = Module.fanCaptures?.[id];
  if (!c) {
    return;
  }
  c.light = light;
  if (light == 1 && !c.bright) {
    c.correct = null;
    c.again();
    return;
  }
  if (!c.gl) {
    const canvas = new OffscreenCanvas(16, 16);
    const gl = canvas.getContext('webgl', { alpha: false, antialias: false, depth: false });
    if (!gl) {
      return;
    }
    const program = gl.createProgram();
    const add = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    };
    add(gl.VERTEX_SHADER, 'attribute vec2 at; varying vec2 uv; void main() { uv = vec2(at.x, 1.0 - at.y); gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0); }');
    add(gl.FRAGMENT_SHADER, 'precision highp float; varying vec2 uv; uniform sampler2D picture; uniform float curve; uniform float scale; uniform float rise; ' +
      'void main() { vec3 c = texture2D(picture, uv).rgb; ' +
      'if (scale > 0.0) { ' +
      'vec3 l = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); ' +
      'l = scale * l + rise * l * l * l * l; ' +
      'c = mix(l * 12.92, 1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, l)); ' +
      '} else { c = pow(c, vec3(curve)); } ' +
      'gl_FragColor = vec4(c, 1.0); }');
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.log('HDR light: ' + gl.getProgramInfoLog(program));
      return;
    }
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 2, 0, 0, 2]), gl.STATIC_DRAW);
    const at = gl.getAttribLocation(program, 'at');
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) {
      gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    }
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) {
      gl.texParameteri(gl.TEXTURE_2D, filter, gl.LINEAR);
    }
    c.gl = gl;
    c.curve = gl.getUniformLocation(program, 'curve');
    c.scale = gl.getUniformLocation(program, 'scale');
    c.rise = gl.getUniformLocation(program, 'rise');
  }
  c.correct = (frame, timestamp, width, height) => {
    const gl = c.gl;
    if (gl.isContextLost()) {
      return new VideoFrame(frame, { timestamp });
    }
    const w = Math.min(frame.displayWidth, width);
    const h = Math.min(frame.displayHeight, height);
    if (gl.canvas.width != w || gl.canvas.height != h) {
      gl.canvas.width = w;
      gl.canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame);
    // about what the same setting does to the middle tones in the Windows app
    gl.uniform1f(c.curve, Math.pow(c.light, -0.55));
    const scale = Math.min(0.66 * c.light, 1);
    gl.uniform1f(c.scale, c.bright ? scale : 0);
    gl.uniform1f(c.rise, Math.min(0.12 * c.light, 1 - scale));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return new VideoFrame(gl.canvas, { timestamp, alpha: 'discard' });
  };
  c.again();
});
// codec: 0 h264, 1 hevc, 2 av1. What the browser can't encode becomes the next best it can
EM_JS(void, fan_web_js_encode, (int id, int keyframe, int configure, int codec, int width, int height, int bitrate, int fps, int constant, int software), {
  const c = Module.fanCaptures?.[id];
  if (!c?.frame) {
    return;
  }
  if (configure) {
    c.wanted = { codec, width, height, bitrate, fps, constant, software };
    c.pace(fps);
    if (!c.configuring) {
      c.configuring = (async () => {
        while (c.wanted) {
          const w = c.wanted;
          c.wanted = null;
          const h264 = ['avc1.640033', 'avc1.4d0033', 'avc1.42e033', 'avc1.42e01f'];
          const strings = [...[[], ['hev1.1.6.L153.B0'], ['av01.0.13M.08', 'av01.0.09M.08']][w.codec], ...h264];
          let chosen;
          for (const hardware of w.software ? ['prefer-software'] : ['prefer-hardware', 'no-preference']) {
            for (const string of strings) {
              const config = { codec: string, width: w.width & ~1, height: w.height & ~1, latencyMode: 'realtime', bitrateMode: w.constant ? 'constant' : 'variable', hardwareAcceleration: hardware };
              if (string.startsWith('avc1')) config.avc = { format: 'annexb' };
              if (string.startsWith('hev1')) config.hevc = { format: 'annexb' };
              // only the asked for codec is worth another round without the graphics card
              if (hardware == 'prefer-hardware' && w.codec && string.startsWith('avc1')) continue;
              // Chrome on Windows gives the graphics card's encoder up to 120 fps at 1080p and only 30 above that, and then
              // the processor's, far too slow for a share. The card's takes more pictures than it was told of (measured, 144 a
              // second told 30): it is told less. It spends bitrate / framerate on each picture, so the bitrate goes down with it
              for (const rate of [w.fps, ...(hardware == 'prefer-hardware' ? [120, 60, 30].filter(r => r < w.fps) : [])]) {
                config.framerate = rate;
                config.bitrate = Math.round(w.bitrate * rate / w.fps);
                try {
                  if ((await VideoEncoder.isConfigSupported(config)).supported) {
                    chosen = config;
                    break;
                  }
                } catch {}
              }
              if (chosen) break;
            }
            if (chosen) break;
          }
          if (!chosen || Module.fanCaptures[id] != c) {
            chosen || _fan_web_encoder_failed(id);
            continue;
          }
          if (!c.encoder || c.encoder.state == 'closed') {
            c.encoder = new VideoEncoder({
              output: chunk => {
                c.behind = 0;
                const data = _malloc(chunk.byteLength);
                chunk.copyTo(new Uint8Array(wasmMemory.buffer, data, chunk.byteLength));
                _fan_web_encoded(id, data, chunk.byteLength, chunk.type == 'key', chunk.timestamp);
                _free(data);
              },
              error: e => { console.log('video encoder: ' + e.message); _fan_web_encoder_failed(id); }
            });
          }
          const same = c.config && c.config.codec == chosen.codec && c.config.width == chosen.width && c.config.height == chosen.height;
          c.encoder.configure(chosen);
          c.config = chosen;
          c.key = c.key || !same;
          const name = stringToNewUTF8((chosen.codec.startsWith('av01') ? 'av1' : chosen.codec.startsWith('hev1') ? 'hevc' : 'h264') +
            (chosen.hardwareAcceleration == 'prefer-hardware' ? '_gpu' : ''));
          _fan_web_encoder_named(id, name);
          _free(name);
        }
        c.configuring = null;
      })();
    }
  }
  if (!c.encoder || c.encoder.state != 'configured' || c.configuring) {
    c.key = true;
    return;
  }
  // A keyframe goes in a bit longer: after it a still screen may bring no other picture
  if (c.encoder.encodeQueueSize > (keyframe ? 8 : 4)) {
    c.key = c.key || !!keyframe;
    ++c.count.full;
    c.behind = c.behind || performance.now();
    // The browser's encoder can stop without an error, the share stood still for good then: a new one is opened
    if (performance.now() - c.behind > 2000) {
      console.warn('video encoder: nothing came out of it for 2 s, opening it again');
      c.behind = 0;
      c.key = true;
      c.encoder.close();
      _fan_web_encoder_failed(id);
    }
    return;
  }
  // the same picture again (a still screen, asked for a keyframe) needs a time of its own
  let time = c.frame.timestamp;
  if (c.last >= time) time = c.last + 1;
  c.last = time;
  const began = performance.now();
  const frame = c.correct ? c.correct(c.frame, time, c.config.width, c.config.height) : new VideoFrame(c.frame, { timestamp: time });
  c.encoder.encode(frame, { keyFrame: !!(keyframe || c.key) });
  c.key = false;
  frame.close();
  // for the debug panel (fan_web_js_page_debug)
  const n = c.count;
  const now = performance.now();
  ++n.sent;
  n.slowest = Math.max(n.slowest, now - began);
  if (now - n.at > 1000) {
    const each = x => Math.round(x * 1000 / (now - n.at));
    Module['fanShare'] = { at: now, text: c.frame.displayWidth + 'x' + c.frame.displayHeight + ' to ' + c.config.width + 'x' + c.config.height + ', ' +
      each(n.came) + ' pictures/s came, ' + each(n.sent) + ' sent, ' + each(n.full) + ' left out (encoder behind), ' +
      (c.config.hardwareAcceleration == 'prefer-hardware' ? 'graphics card' : 'any encoder') + ' told ' + c.config.framerate + ' fps, slowest ' + n.slowest.toFixed(1) +
      ' ms, brightness ' + (c.bright ? 'of an HDR screen, corrected' : c.correct ? 'by the setting' : 'as it came') };
    c.count = { came: 0, sent: 0, full: 0, slowest: 0, at: now };
  }
});
EM_JS(char*, fan_web_js_camera, (int index, int field), {
  let all = Module.fanCameras;
  if (!all) {
    all = Module.fanCameras = { list: [] };
    const refresh = () => navigator.mediaDevices?.enumerateDevices().then(l => { all.list = l.filter(d => d.kind == 'videoinput' && d.deviceId); Module.fanDevicesVersion = (Module.fanDevicesVersion ?? 0) + 1; }).catch(() => {});
    navigator.mediaDevices?.addEventListener('devicechange', refresh);
    refresh();
  }
  const d = all.list[index];
  return d ? stringToNewUTF8(field ? d.label || 'Camera ' + (index + 1) : d.deviceId) : 0;
});

module fan.graphics.video.screen;

import fan.web.page;
import fan.graphics.loco;
import fan.graphics.vulkan.core;

namespace fan::graphics {
  // ---- encode ----
  struct screen_encode_t::state_t {
    std::mutex mutex;
    std::condition_variable came;
    int id = 0;               // 0: no capture
    bool asked = false;       // the dialog is open, or the picture came already
    std::uint64_t pictures = 0, taken = 0;
    std::uint32_t width = 0, height = 0;
    bool hdr = false;         // of an HDR screen, as far as the page can tell
    bool bright = false;       // the picture of an HDR screen came too bright
    bool light_bright = false; // what the page was last told the light for
    f32_t light = 1.f;
    bool ended = false, failed = false;
    bool encoder_failed = false;
    std::vector<encode_data_t> packets;
    std::string encoder_name;
    // what the open encoder was set to
    int codec = -1, configured_width = 0, configured_height = 0, bitrate = 0, fps = 0;
    std::chrono::steady_clock::time_point last_read;
  };
  static std::mutex captures_mutex;
  static std::unordered_map<int, std::weak_ptr<screen_encode_t::state_t>> captures;

  static std::shared_ptr<screen_encode_t::state_t> find_capture(int id) {
    std::lock_guard<std::mutex> guard(captures_mutex);
    auto it = captures.find(id);
    return it == captures.end() ? nullptr : it->second.lock();
  }
  void capture_event(int id, auto&& f) {
    if (auto s = find_capture(id)) {
      {
        std::lock_guard<std::mutex> guard(s->mutex);
        if (s->id != id) {
          return;
        }
        f(*s);
      }
      s->came.notify_all();
    }
  }

  screen_encode_t::screen_encode_t() : state(std::make_shared<state_t>()) {}
  screen_encode_t::~screen_encode_t() {
    close_screen();
  }
  bool screen_encode_t::open() {
    config_.frame_rate = 30;
    config_.codec = codec_config_t::H264;
    config_.rate_control = codec_config_t::VBR;
    config_.bitrate = 10000000;
    config_.width = 1280;
    config_.height = 720;
    get_camera_devices(); // the browser answers later
    return encoder_.open(config_);
  }

  void screen_encode_t::set_user_resolution(std::uint32_t width, std::uint32_t height) {
    config_.width = width;
    config_.height = height;
    user_set_resolution = true;
    user_width = width;
    user_height = height;
    update_flags |= codec_update_e::codec;
  }
  void screen_encode_t::set_camera(bool enabled, const std::string& device_id) {
    std::lock_guard<std::mutex> lock(source_mutex_);
    if (enabled == want_camera_ && (!enabled || device_id == wanted_camera_id_)) {
      return;
    }
    want_camera_ = enabled;
    wanted_camera_id_ = device_id;
    source_changed_ = true;
  }
  void screen_encode_t::poll_source() {
    if (!source_changed_.exchange(false)) {
      return;
    }
    close_screen();
    std::lock_guard<std::mutex> lock(source_mutex_);
    camera_active_ = want_camera_;
    camera_id_ = wanted_camera_id_;
  }
  void screen_encode_t::close_screen() {
    int id;
    {
      std::lock_guard<std::mutex> guard(state->mutex);
      id = std::exchange(state->id, 0);
      state->asked = false;
      state->packets.clear();
      state->codec = -1;
    }
    capturing_ = false;
    if (id) {
      {
        std::lock_guard<std::mutex> guard(captures_mutex);
        captures.erase(id);
      }
      on_page([id] { fan_web_js_capture_close(id); }, false);
      state->came.notify_all();
    }
  }
  void screen_encode_t::cancel_capture_open() {
    if (!capturing_) {
      close_screen();
    }
  }

  bool screen_encode_t::screen_read() {
    poll_source();
    auto began = std::chrono::steady_clock::now();
    auto& s = *state;
    std::unique_lock<std::mutex> lock(s.mutex);
    if (!s.asked) {
      static std::atomic<int> next_id = 1;
      int id = next_id++;
      s.id = id;
      s.asked = true;
      s.pictures = s.taken = 0;
      s.light = 1.f;
      s.hdr = s.bright = s.light_bright = false;
      s.ended = s.failed = s.encoder_failed = false;
      {
        std::lock_guard<std::mutex> guard(captures_mutex);
        captures[id] = state;
      }
      lock.unlock();
      on_page([id, camera = (bool)camera_active_, device = camera_id_, fps = std::max(config_.frame_rate, 1)] {
        fan_web_js_capture_open(id, camera, device.c_str(), fps);
      }, false);
      lock.lock();
    }
    if (f32_t light = camera_active_ ? 1.f : std::clamp(mdscr.hdr_exposure.load(), 0.2f, 2.f); s.pictures && (light != s.light || s.bright != s.light_bright)) {
      s.light = light;
      s.light_bright = s.bright;
      int id = s.id;
      lock.unlock();
      on_page([id, light] { fan_web_js_capture_light(id, light); }, false);
      lock.lock();
    }
    // the dialog stays open as long as the person takes, a still screen brings a picture now and then
    s.came.wait_for(lock, std::chrono::milliseconds(100), [&] { return s.pictures != s.taken || s.ended || !s.asked; });
    if (s.ended || !s.asked) {
      bool gone = s.ended;
      lock.unlock();
      close_screen();
      if (gone) {
        capture_open_failed = true;
      }
      return false;
    }
    auto now = std::chrono::steady_clock::now();
    if (s.pictures == s.taken) {
      if (!s.pictures || (!(encode_write_flags & codec_update_e::force_keyframe) && now - s.last_read < std::chrono::milliseconds(100))) {
        return false;
      }
    }
    new_frames += s.pictures - s.taken;
    s.taken = s.pictures;
    s.last_read = now;
    mdscr.Geometry.Resolution = {s.width, s.height};
    mdscr.Geometry.LineSize = s.width * 4;
    mdscr.hdr_active = s.hdr || s.light != 1.f;
    lock.unlock();
    if (!capturing_.exchange(true)) {
      resolution_manager.detect_and_set_optimal(*this);
    }
    screen_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(now - began).count();
    return true;
  }

  bool screen_encode_t::encode_write() {
    auto& s = *state;
    std::uint8_t flags = encode_write_flags.exchange(0);
    std::uint8_t update = update_flags.exchange(0);
    f32_t scale = encoder_.output_scale_.load(std::memory_order_relaxed);
    int width = std::max(2, (int)(config_.width * scale) & ~1), height = std::max(2, (int)(config_.height * scale) & ~1);
    std::unique_lock<std::mutex> lock(s.mutex);
    if (!s.id) {
      return false;
    }
    if (update) {
      encoder_.active_bitrate_ = config_.bitrate;
    }
    int fps = std::max(config_.frame_rate, 1);
    int bitrate = encoder_.active_bitrate_ > 0 ? (int)encoder_.active_bitrate_ : config_.bitrate;
    bool failed = std::exchange(s.encoder_failed, false);
    bool configure = failed || (update & ~codec_update_e::scaling_quality) || s.codec != config_.codec || s.configured_width != width ||
      s.configured_height != height || s.bitrate != bitrate || s.fps != fps;
    if (configure) {
      s.codec = config_.codec;
      s.configured_width = width;
      s.configured_height = height;
      s.bitrate = bitrate;
      s.fps = fps;
      encoder_.active_bitrate_ = bitrate;
    }
    int id = s.id;
    lock.unlock();
    on_page([id, configure, keyframe = (bool)(flags & codec_update_e::force_keyframe), codec = (int)config_.codec, width, height, bitrate,
      fps, constant = config_.rate_control == codec_config_t::CBR, software = config_.software_only] {
      fan_web_js_encode(id, keyframe, configure, codec, width, height, bitrate, fps, constant, software);
    }, false);
    lock.lock();
    // most come out in a few ms: then this frame goes out now, not with the next one
    s.came.wait_for(lock, std::chrono::milliseconds(std::clamp(700 / std::max(config_.frame_rate, 1), 4, 25)), [&] {
      return !s.packets.empty() || s.encoder_failed || !s.id;
    });
    if (s.encoder_name != encoder_.get_codec_name()) {
      std::lock_guard<std::mutex> guard(encoder_.name_mutex_);
      encoder_.codec_name_ = s.encoder_name;
    }
    if (s.encoder_failed) {
      encode_write_flags |= codec_update_e::force_keyframe;
      return false;
    }
    return true;
  }
  std::size_t screen_encode_t::encode_read(std::uint8_t** data) {
    std::lock_guard<std::mutex> guard(state->mutex);
    if (state->packets.empty()) {
      return 0;
    }
    current_packet_ = std::move(state->packets.front());
    state->packets.erase(state->packets.begin());
    *data = current_packet_.data.data();
    return current_packet_.data.size();
  }

  void resolution_manager_t::detect_and_set_optimal(screen_encode_t& encoder) {
    if (auto_detected) {
      return;
    }
    auto size = encoder.mdscr.Geometry.Resolution;
    if (!size.x || !size.y) {
      return;
    }
    detected_info.screen_width = size.x;
    detected_info.screen_height = size.y;
    detected_info.screen_aspect = (f32_t)size.x / size.y;
    detected_info.optimal_resolution = resolution_system_t::get_optimal_resolution(size.x, size.y);
    detected_info.matching_aspect_resolutions = resolution_system_t::get_resolutions_by_aspect(detected_info.screen_aspect, 0.02f);
    auto_detected = true;
  }

  std::vector<camera_device_t> get_camera_devices() {
    std::vector<camera_device_t> devices;
    on_page([&] {
      for (int i = 0;; ++i) {
        char* id = fan_web_js_camera(i, 0);
        if (!id) {
          break;
        }
        char* name = fan_web_js_camera(i, 1);
        devices.push_back({id, name ? name : ""});
        std::free(name);
        std::free(id);
      }
    });
    return devices;
  }

  // ---- decode ----
  struct screen_decode_t::state_t {
    std::optional<fan::web::video_decoder_t> video; // made, used and gone on the page's thread: the browser's objects are
    fan::graphics::image_t image = fan::graphics::image_t::invalid(); // the thread that draws
    void* shown = nullptr; // the view it has
    std::mutex mutex;
    std::condition_variable came;
    std::uint64_t sent = 0;          // packets given, the number of the last one. Never starts over: a picture of before can still come
    std::uint64_t received = 0, told = 0;
    std::uint64_t answered = 0;      // the last packet whose picture came, or that was skipped
    std::uint64_t behind = 0;        // pictures the browser's decoder keeps to itself
    bool opening = true;             // no picture yet since it was opened
    fan::vec2ui size;
    std::string codec;
    // told to debug_values: refreshed by the page's thread with a packet, once a second
    fan::web::video_decoder_t::debug_t debug;
    f64_t debug_at = 0;
    f64_t waited_ms = 0, waited_told = 0; // the longest wait for the browser's picture
    std::uint64_t late = 0; // packets whose picture did not come in time
  };

  std::vector<std::pair<std::string, std::string>> screen_decode_t::debug_values() {
    auto& s = *state;
    std::lock_guard<std::mutex> guard(s.mutex);
    if (!s.debug.given) {
      return {};
    }
    auto& d = s.debug;
    return {
      {"Codec", s.codec + (d.hardware ? " (graphics card asked for)" : " (no graphics card decoder)") + (d.way == 1 ? ", over a canvas" : d.way == 2 ? ", copied as planes" : "")},
      {"Browser's decoder", std::format("slowest {:.0f} ms, queue {} (peak {})", d.slowest_ms, d.queue, d.queue_peak)},
      {"Waited for a picture", std::format("{:.0f} ms at most, {} too late", s.waited_told, s.late)},
      {"Given, pictures back", std::format("{}, {}", d.given, d.pictures)},
      {"Skipped", std::format("{} full queue, {} until a keyframe, {} errors", d.skipped_full, d.skipped_key, d.errors)},
      {"Flashes in the picture", d.flashes},
    };
  }

  screen_decode_t::screen_decode_t() : state(std::make_shared<state_t>()) {
    // counted as they are decoded, drawn or not. The browser gives them on the page's thread
    on_page([&] { state->video.emplace(); });
    state->video->on_picture = [weak = std::weak_ptr<state_t>(state)](void*) {
      if (auto s = weak.lock()) {
        {
          std::lock_guard<std::mutex> guard(s->mutex);
          ++s->received;
          s->opening = false;
          std::uint64_t number = s->video->picture_number();
          s->answered = std::max(s->answered, number);
          // A picture that was only late once is no decoder that keeps some. This stayed counted for good: nothing was
          // waited for from then on, a picture that came right after was shown with the next one, or not at all
          s->behind = std::min(s->behind, s->sent - std::min(number, s->sent));
        }
        s->came.notify_all();
      }
    };
  }
  screen_decode_t::~screen_decode_t() {
    on_page([s = state] { s->video.reset(); }, false);
  }
  bool screen_decode_t::open() {
    open_ = true;
    return fan::web::video_decoder_t::supported();
  }
  void screen_decode_t::close() {
    on_page([s = state] { if (s->video) s->video->reset(); }, false);
    std::lock_guard<std::mutex> guard(state->mutex);
    state->told = state->received;
    state->answered = state->sent;
    state->behind = 0;
    state->opening = true;
  }

  screen_decode_t::decode_data_t screen_decode_t::decode(void* data, std::uintptr_t length, fan::graphics::shape_t&) {
    if (update_flags.exchange(0) & codec_update_e::codec) {
      close();
      reload_codec_cb();
    }
    decode_data_t result;
    auto& s = *state;
    std::span<const std::uint8_t> packet((const std::uint8_t*)data, length);
    bool keyframe = !fan::web::detect_codec(packet).empty();
    std::unique_lock<std::mutex> lock(s.mutex);
    std::uint64_t number = ++s.sent;
    lock.unlock();
    on_page([s = state, copy = std::vector<std::uint8_t>(packet.begin(), packet.end()), keyframe, number] {
      bool taken = s->video->decode(copy, keyframe, number);
      std::string codec = s->video->codec();
      std::lock_guard<std::mutex> guard(s->mutex);
      s->codec = std::move(codec);
      if (f64_t now = emscripten_get_now(); now - s->debug_at > 1000) {
        s->debug_at = now;
        s->debug = s->video->take_debug();
        s->waited_told = std::exchange(s->waited_ms, 0);
      }
      if (s->video->size().x) {
        s->size = s->video->size();
      }
      if (!taken) {
        s->answered = std::max(s->answered, number);
        s->came.notify_all();
      }
    }, false);
    lock.lock();
    // a keyframe can take the browser a while: it opens the decoder first
    f64_t wait_from = emscripten_get_now();
    std::uint64_t ahead = more_waiting.load(std::memory_order_relaxed) && !s.opening ? 2 : 0;
    bool in_time = s.came.wait_for(lock, std::chrono::milliseconds(keyframe && s.opening ? 500 : 60), [&] {
      return s.answered + s.behind + ahead >= number;
    });
    s.waited_ms = std::max(s.waited_ms, emscripten_get_now() - wait_from);
    s.late += !in_time;
    if (!in_time) {
      s.behind = number - s.answered;
    }
    decoder_.codec_name_ = s.codec;
    if (s.received != s.told) {
      s.told = s.received;
      result.type = 1;
      result.gpu_slot = 0;
      result.gpu_frame_id = s.received;
      result.image_size = decoded_size = s.size.x ? s.size : fan::vec2ui(1, 1);
      result.stride[0] = result.image_size;
      result.pixel_format = image_format_e::nv12;
    }
    return result;
  }

  bool screen_decode_t::show_gpu_frame(const decode_data_t&, fan::graphics::shape_t& shape) {
    auto& s = *state;
    void* view = nullptr;
    VkImageView fresh = VK_NULL_HANDLE;
    fan::vec2ui size;
    // the newest decoded picture into its texture
    on_page([&] {
      s.video->update((WGPUDevice)web_device(), true);
      view = s.video->view();
      size = s.video->size();
      if (view && view != s.shown) {
        fresh = (VkImageView)web_image_view(view);
      }
    });
    if (!view) {
      return false;
    }
    if (fresh) {
      auto& vk = gloco()->context.vk;
      if (!s.image.valid()) {
        s.image = vk.image_create_from_view(fresh, VK_NULL_HANDLE, size, VK_FORMAT_R8G8B8A8_UNORM);
      }
      else {
        vkDestroyImageView(vk.device, std::exchange(vk.image_get(s.image).image_view, fresh), nullptr);
      }
      gloco()->image_list[s.image].size = fan::vec2(size.x, size.y);
      s.shown = view;
    }
    {
      std::lock_guard<std::mutex> guard(s.mutex);
      s.size = decoded_size = size;
    }
    shape.set_image(s.image);
    return true;
  }
}

extern "C" {
  EMSCRIPTEN_KEEPALIVE void fan_web_capture_frame(int id, int width, int height, int hdr) {
    fan::graphics::capture_event(id, [&](auto& s) {
      ++s.pictures;
      s.hdr = hdr != 0;
      s.bright = hdr == 2;
      s.width = width;
      s.height = height;
    });
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_capture_ended(int id, int failed) {
    fan::graphics::capture_event(id, [&](auto& s) {
      s.ended = true;
      s.failed = failed;
    });
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_encoded(int id, const unsigned char* data, int size, int keyframe, double timestamp) {
    fan::graphics::capture_event(id, [&](auto& s) {
      s.packets.push_back({std::vector<std::uint8_t>(data, data + size), (bool)keyframe, (std::int64_t)timestamp});
    });
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_encoder_failed(int id) {
    fan::graphics::capture_event(id, [](auto& s) { s.encoder_failed = true; });
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_encoder_named(int id, const char* name) {
    fan::graphics::capture_event(id, [&](auto& s) { s.encoder_name = name; });
  }
}

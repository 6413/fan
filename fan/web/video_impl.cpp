module;

#include <webgpu/webgpu.h>
#include <emscripten.h>
#include <emscripten/val.h>
#include <emscripten/bind.h>
#include <emscripten/em_js.h>

// this emscripten keeps the browser's WebGPU objects in a table of its own, with no way to them from emscripten::val:
// what needs them is written in JS
EM_JS_DEPS(fan_web_video, "$WebGPU,$Emval,$stringToNewUTF8");
// Linux on a computer: Chrome's way from its video to WebGPU doesn't wait for the picture there. On Intel graphics up to
// a third of them came out black, with importExternalTexture and without a hardware decoder too
EM_JS(int, fan_web_js_picture_unsafe, (), {
  return /Linux/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent) ? 1 : 0;
});
// Looks for pictures that flash: 16x9 dots of each one are read back, a moment later. One counts when most of it gets
// brighter or darker at once and is back as before within a few pictures. A cut to something else stays as it is then
EM_JS(void, fan_web_js_watch_open, (), {
 // only looks: whatever goes wrong in it turns it off, the picture goes on
 Module.fanWatch ??= (my, device, target) => {
  if (Module.fanWatchOff) {
    return;
  }
  try {
    look(my, device, target);
  } catch (e) {
    Module.fanWatchOff = String(e).slice(0, 200);
    console.error('looking for flashes stopped: ' + Module.fanWatchOff);
  }
 };
 const look = (my, device, target) => {
  let w = my.watch;
  if (w?.device != device) {
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var s: sampler;
      @group(0) @binding(1) var picture: texture_2d<f32>;
      struct out_t { @builtin(position) at: vec4f, @location(0) uv: vec2f };
      @vertex fn vs(@builtin(vertex_index) i: u32) -> out_t {
        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
        return out_t(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
      }
      @fragment fn fs(p: out_t) -> @location(0) vec4f {
        var sum = vec3f(0.0);
        for (var y = 0; y < 4; y++) {
          for (var x = 0; x < 4; x++) {
            sum += textureSampleLevel(picture, s, p.uv + (vec2f(f32(x), f32(y)) - 1.5) / vec2f(64.0, 36.0), 0.0).rgb;
          }
        }
        return vec4f(vec3f(dot(sum / 16.0, vec3f(0.2126, 0.7152, 0.0722))), 1.0);
      }` });
    w = my.watch = { device, buffers: [], last: null, from: null, since: 0, flashes: 0, text: '', now: 0,
      small: device.createTexture({ size: [16, 9], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }),
      sampler: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }),
      pipeline: device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: 'rgba8unorm' }] } }) };
    for (let i = 0; i < 4; ++i) {
      w.buffers.push({ busy: false, buffer: device.createBuffer({ size: 256 * 9, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) });
    }
    w.see = dots => {
      const mean = d => d.reduce((a, b) => a + b, 0) / d.length;
      // the share of the picture that went the same way, 0 when it stayed
      const moved = (a, b) => {
        let up = 0, down = 0;
        for (let i = 0; i < a.length; ++i) {
          up += b[i] - a[i] > 13;
          down += a[i] - b[i] > 13;
        }
        return Math.max(up, down) / a.length;
      };
      w.now = mean(dots);
      if (w.from) {
        if (moved(w.from, dots) < 0.15) {
          ++w.flashes;
          const percent = v => Math.round(v / 2.55);
          w.text = percent(mean(w.from)) + '% -> ' + percent(w.peak) + '% for ' + w.since + (w.since > 1 ? ' pictures' : ' picture');
          w.at = performance.now();
          w.from = null;
        } else if (++w.since > 8) {
          w.from = null;
        }
      } else if (w.last && moved(w.last, dots) > 0.6) {
        w.from = w.last;
        w.peak = w.now;
        w.since = 1;
      }
      w.last = dots;
    };
  }
  const free = w.buffers.find(b => !b.busy);
  if (!free) {
    return;
  }
  if (w.of != target) {
    w.of = target;
    w.group = device.createBindGroup({ layout: w.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: w.sampler }, { binding: 1, resource: target.createView() }] });
  }
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: w.small.createView(), loadOp: 'clear', storeOp: 'store' }] });
  pass.setPipeline(w.pipeline);
  pass.setBindGroup(0, w.group);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer({ texture: w.small }, { buffer: free.buffer, bytesPerRow: 256 }, [16, 9]);
  device.queue.submit([encoder.finish()]);
  free.busy = true;
  free.buffer.mapAsync(GPUMapMode.READ).then(() => {
    const bytes = new Uint8Array(free.buffer.getMappedRange());
    const dots = [];
    for (let i = 0; i < 16 * 9; ++i) {
      dots.push(bytes[Math.floor(i / 16) * 256 + (i % 16) * 4]);
    }
    free.buffer.unmap();
    free.busy = false;
    w.see(dots);
  }).catch(() => {}); // the graphics card is gone
 };
});
EM_JS(void, fan_web_js_picture_watch, (int id, WGPUDevice device, WGPUTexture texture), {
  const my = Module.fanPicture?.of.get(id);
  my && Module.fanWatch(my, WebGPU.mgrDevice.get(device), WebGPU.mgrTexture.get(texture));
});
EM_JS(char*, fan_web_js_picture_flashes, (int id), {
  const w = Module.fanPicture?.of.get(id)?.watch;
  if (!w) {
    return 0;
  }
  const text = w => w.flashes + (w.flashes ? ' (the last ' + Math.round((performance.now() - w.at) / 1000) + ' s ago: ' + w.text + ')' : '');
  // the finished page is watched too: none in either is one the browser or the screen makes
  const page = Module.fanPageWatched?.watch;
  return stringToNewUTF8((Module.fanWatchOff ? 'no longer looked for (' + Module.fanWatchOff + '), ' : "") + text(w) + (page ? ', on the finished page ' + text(page) : '') +
    '. Brightness now ' + Math.round(w.now / 2.55) + '%, ' + (matchMedia('(dynamic-range: high)').matches ? 'HDR' : 'SDR') + ' screen');
});
// A decoded picture into a texture, closes it. Returns how:
// 0: the browser's own way
// 1: over a canvas in memory. Firefox takes no video picture, it threw and the page stood still. Tens of ms where the
//    browser has to fetch the picture back from the graphics card
// 2: its brightness and colour planes (or its RGB, in Firefox) copied out and drawn into it, where the browser's way is not safe:
//    2 ms for a picture decoded in software. It is there later, fan_web_js_picture_done says when
// -1: the last one is still on its way, this one was not taken
EM_JS(int, fan_web_js_picture, (int id, WGPUDevice device_handle, WGPUTexture texture, emscripten::EM_VAL handle, int width, int height, int unsafe), {
  const device = WebGPU.mgrDevice.get(device_handle);
  const queue = device.queue;
  const target = WebGPU.mgrTexture.get(texture);
  const frame = Emval.toValue(handle);
  const all = Module.fanPicture ??= { canvas: false, planes: !!unsafe, unsafe: !!unsafe, of: new Map() };
  let my = all.of.get(id);
  if (!my) {
    all.of.set(id, my = { busy: false, done: false });
  }
  if (my.busy) {
    return -1;
  }
  const colour = frame.colorSpace;
  const hdr = colour && (colour.transfer == 'pq' || colour.transfer == 'hlg');
  const packed = { BGRX: 'bgra8unorm', BGRA: 'bgra8unorm', RGBX: 'rgba8unorm', RGBA: 'rgba8unorm' }[frame.format];
  if (all.planes && !hdr && (packed || frame.format == 'I420' || frame.format == 'NV12')) {
    const nv12 = frame.format == 'NV12';
    const w = frame.visibleRect.width;
    const h = frame.visibleRect.height;
    const cw = (w + 1) >> 1;
    const ch = (h + 1) >> 1;
    const matrix = colour?.matrix ?? (h >= 720 ? 'bt709' : 'smpte170m');
    const full = colour?.fullRange ? 1 : 0;
    const key = [frame.format, w, h, matrix, full].join();
    if (my.key != key || my.device != device) {
      my.textures?.forEach(t => t.destroy());
      const plane = (format, x, y) => device.createTexture({ size: [x, y], format, usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING });
      my.textures = packed ? [plane(packed, w, h)] : nv12 ? [plane('r8unorm', w, h), plane('rg8unorm', cw, ch)] : [plane('r8unorm', w, h), plane('r8unorm', cw, ch), plane('r8unorm', cw, ch)];
      my.sizes = [[w, h], [cw, ch], [cw, ch]];
      const [kr, kb] = matrix == 'bt709' ? [0.2126, 0.0722] : matrix == 'bt2020-ncl' ? [0.2627, 0.0593] : [0.299, 0.114];
      const kg = 1 - kr - kb;
      const y_scale = full ? 1 : 255 / 219;
      const c_scale = full ? 1 : 255 / 224;
      const n = x => x.toFixed(6);
      const yuv = `
          let y = (textureSample(luma, s, p.uv).r - ${n(full ? 0 : 16 / 255)}) * ${n(y_scale)};
          let c = (${nv12 ? 'textureSample(cb, s, p.uv).rg' : 'vec2f(textureSample(cb, s, p.uv).r, textureSample(cr, s, p.uv).r)'} - ${n(128 / 255)}) * ${n(c_scale)};
          return vec4f(y + ${n(2 * (1 - kr))} * c.y, y - ${n(2 * kb * (1 - kb) / kg)} * c.x - ${n(2 * kr * (1 - kr) / kg)} * c.y, y + ${n(2 * (1 - kb))} * c.x, 1.0);`;
      const code = `
        @group(0) @binding(0) var s: sampler;
        @group(0) @binding(1) var luma: texture_2d<f32>;
        ${packed ? '' : '@group(0) @binding(2) var cb: texture_2d<f32>;'}
        ${packed || nv12 ? '' : '@group(0) @binding(3) var cr: texture_2d<f32>;'}
        struct out_t { @builtin(position) at: vec4f, @location(0) uv: vec2f };
        @vertex fn vs(@builtin(vertex_index) i: u32) -> out_t {
          let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
          return out_t(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
        }
        @fragment fn fs(p: out_t) -> @location(0) vec4f {
          ${packed ? 'return vec4f(textureSample(luma, s, p.uv).rgb, 1.0);' : yuv}
        }`;
      const module = device.createShaderModule({ code });
      my.pipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: 'rgba8unorm' }] } });
      const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
      my.group = device.createBindGroup({ layout: my.pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: sampler }, ...my.textures.map((t, i) => ({ binding: i + 1, resource: t.createView() }))] });
      my.key = key;
      my.device = device;
    }
    const bytes = frame.allocationSize();
    if (my.memory?.byteLength != bytes) {
      my.memory = new Uint8Array(bytes);
    }
    my.busy = true;
    frame.copyTo(my.memory).then(layout => {
      // the decoder was closed or its texture replaced meanwhile
      if (all.of.get(id) != my) {
        return;
      }
      my.textures.forEach((t, i) => queue.writeTexture({ texture: t }, my.memory, { offset: layout[i].offset, bytesPerRow: layout[i].stride }, my.sizes[i]));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(my.pipeline);
      pass.setBindGroup(0, my.group);
      pass.draw(3);
      pass.end();
      queue.submit([encoder.finish()]);
      my.done = true;
    }).catch(e => {
      console.warn('the planes of the picture could not be copied, it goes over a canvas now: ' + e.message);
      all.planes = false;
    }).finally(() => {
      frame.close();
      my.busy = false;
    });
    return 2;
  }
  my.done = true;
  if (!all.canvas && !all.unsafe) {
    try {
      queue.copyExternalImageToTexture({ source: frame }, { texture: target }, [width, height]);
      frame.close();
      return 0;
    } catch (e) {
      if (!(e instanceof TypeError)) {
        console.error('the picture could not be copied: ' + e.message);
        frame.close();
        return 0;
      }
      all.canvas = true;
    }
  }
  if (all.context?.canvas.width != width || all.context?.canvas.height != height) {
    all.context = new OffscreenCanvas(width, height).getContext('2d', { alpha: false, willReadFrequently: true });
  }
  all.context.drawImage(frame, 0, 0, width, height);
  frame.close();
  queue.copyExternalImageToTexture({ source: all.context.canvas }, { texture: target }, [width, height]);
  return 1;
});
// true once for each picture that got into the texture
EM_JS(int, fan_web_js_picture_done, (int id), {
  const my = Module.fanPicture?.of.get(id);
  const done = my?.done;
  if (done) {
    my.done = false;
  }
  return done ? 1 : 0;
});
// the texture goes away: a picture on its way is thrown away
EM_JS(void, fan_web_js_picture_end, (int id), {
  const of = Module.fanPicture?.of;
  const my = of?.get(id);
  my?.textures?.forEach(t => t.destroy());
  my?.watch?.small.destroy();
  my?.watch?.buffers.forEach(b => b.buffer.destroy());
  of?.delete(id);
});

module fan.web.video;

import std;

using emscripten::val;

namespace {
  // the first byte of each NAL unit, or -1 at the end
  struct nal_reader_t {
    std::span<const std::uint8_t> data;
    std::size_t at = 0;

    std::span<const std::uint8_t> next() {
      for (; at + 3 < data.size(); ++at) {
        if (data[at] == 0 && data[at + 1] == 0 && data[at + 2] == 1) {
          at += 3;
          return data.subspan(at);
        }
      }
      return {};
    }
  };

  bool has_start_code(std::span<const std::uint8_t> p) {
    return p.size() > 4 && p[0] == 0 && p[1] == 0 && (p[2] == 1 || (p[2] == 0 && p[3] == 1));
  }

  // the payload of the AV1 sequence header OBU, empty when the packet has none
  std::span<const std::uint8_t> av1_sequence_header(std::span<const std::uint8_t> p) {
    std::size_t at = 0;
    while (at < p.size()) {
      std::uint8_t head = p[at++];
      if (head & 0x80) {
        return {};
      }
      if (head & 4) {
        ++at;
      }
      std::size_t length = 0;
      if (head & 2) {
        for (int i = 0; i < 8 && at < p.size(); ++i) {
          std::uint8_t b = p[at++];
          length |= (std::size_t)(b & 0x7f) << (i * 7);
          if (!(b & 0x80)) {
            break;
          }
        }
      }
      else {
        length = at < p.size() ? p.size() - at : 0;
      }
      if (at > p.size() || length > p.size() - at) {
        return {};
      }
      if (((head >> 3) & 15) == 1) {
        return p.subspan(at, length);
      }
      at += length;
    }
    return {};
  }

  std::string h264_string(std::span<const std::uint8_t> p) {
    nal_reader_t nals {p};
    for (auto n = nals.next(); !n.empty(); n = nals.next()) {
      if ((n[0] & 0x1f) == 7 && n.size() > 3) {
        return std::format("avc1.{:02x}{:02x}{:02x}", n[1], n[2], n[3]);
      }
    }
    return {};
  }

  struct hevc_info_t {
    int profile = 0;
    fan::vec2ui size {0, 0};
  };

  // The profile and the picture's size from the sequence parameter set
  hevc_info_t hevc_info(std::span<const std::uint8_t> p) {
    std::span<const std::uint8_t> nal;
    nal_reader_t nals {p};
    for (auto n = nals.next(); !n.empty(); n = nals.next()) {
      if (((n[0] >> 1) & 0x3f) == 33) {
        nal = n;
        break;
      }
    }
    // 00 00 03 stands for 00 00 inside a unit. The set is far shorter than 256 bytes up to the size
    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 2; i < nal.size() && i < 256; ++i) {
      if (nal[i] == 3 && i >= 4 && nal[i - 1] == 0 && nal[i - 2] == 0) {
        continue;
      }
      bytes.push_back(nal[i]);
    }
    std::size_t at = 0;
    auto bits = [&](int count) {
      std::uint32_t v = 0;
      for (; count > 0; --count, ++at) {
        v = v << 1 | (at / 8 < bytes.size() ? bytes[at / 8] >> (7 - at % 8) & 1 : 0);
      }
      return v;
    };
    auto exp_golomb = [&] {
      int zeros = 0;
      while (zeros < 31 && at / 8 < bytes.size() && !bits(1)) {
        ++zeros;
      }
      return (1u << zeros) - 1 + bits(zeros);
    };
    hevc_info_t out;
    bits(4);
    int layers = bits(3);
    bits(1);
    bits(3);
    out.profile = bits(5);
    at += 88;
    std::array<std::pair<bool, bool>, 8> layer {};
    if (layers) {
      for (int i = 0; i < 8; ++i) {
        layer[i].first = bits(1) && i < layers;
        layer[i].second = bits(1) && i < layers;
      }
      for (auto [has_profile, has_level] : layer) {
        at += (has_profile ? 88 : 0) + (has_level ? 8 : 0);
      }
    }
    exp_golomb();
    std::uint32_t chroma = exp_golomb();
    if (chroma == 3) {
      bits(1);
    }
    std::uint32_t w = exp_golomb(), h = exp_golomb();
    if (bits(1)) {
      std::uint32_t left = exp_golomb(), right = exp_golomb(), top = exp_golomb(), bottom = exp_golomb();
      w -= (left + right) * (chroma == 1 || chroma == 2 ? 2 : 1);
      h -= (top + bottom) * (chroma == 1 ? 2 : 1);
    }
    if (at / 8 < bytes.size() && w && h && w <= 16384 && h <= 16384) {
      out.size = {w, h};
    }
    return out;
  }

  struct stream_t {
    // the names to try, the likeliest first
    std::vector<std::string> names;
    // {0, 0}: the browser finds it out itself
    fan::vec2ui size {0, 0};
    bool operator==(const stream_t&) const = default;
  };

  // What a keyframe says about its stream. The browser reads the real parameters from the data, the name only has to
  // allow them: level 5.1 covers 4K at 60 fps
  stream_t read_stream(std::string_view codec, std::span<const std::uint8_t> p) {
    stream_t out;
    if (codec == "h264") {
      if (auto name = h264_string(p); !name.empty()) {
        out.names = {name};
      }
    }
    else if (codec == "hevc") {
      // Chromium cuts HEVC to 1280x720 when it isn't told the size
      auto info = hevc_info(p);
      out.size = info.size;
      out.names = {info.profile == 2 ? "hev1.2.4.L153.B0" : info.profile == 4 ? "hev1.4.10.L153.B0" : "hev1.1.6.L153.B0"};
    }
    else if (codec == "av1") {
      auto sequence = av1_sequence_header(p);
      int profile = sequence.empty() ? 0 : sequence[0] >> 5;
      out.names = {std::format("av01.{}.13M.08", profile), std::format("av01.{}.13M.10", profile)};
    }
    return out;
  }

  val global(const char* name) { return val::global(name); }

  int next_id = 1;
  std::unordered_map<int, std::weak_ptr<fan::web::video_decoder_t::state_t>> states;
}

namespace fan::web {
  struct video_decoder_t::state_t : std::enable_shared_from_this<state_t> {
    struct packet_t {
      std::vector<std::uint8_t> data;
      bool keyframe;
      std::uint64_t number;
    };
    struct given_t {
      f64_t timestamp, when;
      std::uint64_t number;
    };

    int id = 0;
    std::function<void(void*)>* on_picture = nullptr;
    // counts the decoders: an answer or an error of one that was replaced is told apart from the open one's
    int generation = 0;
    val decoder = val::undefined();
    val pending = val::undefined();
    std::string kind, codec, error;
    std::string failed_kind;
    stream_t stream;
    bool configuring = false, wait_key = true, want_key = false;
    // the packets that came while the browser was asked what it can decode
    std::vector<packet_t> waiting;
    f64_t timestamp = 0;
    std::uint64_t frames = 0;
    debug_t debug;
    std::deque<given_t> given;
    std::uint64_t picture_number = 0;

    WGPUTexture texture = nullptr;
    WGPUTextureView view = nullptr;
    // the one before, of another size: drawn until there is a picture in the new one. A frame that draws a destroyed
    // texture is lost as a whole
    WGPUTexture old_texture = nullptr;
    WGPUTextureView old_view = nullptr;
    std::uint64_t old_until = 0;
    fan::vec2ui size {0, 0};
    // a picture is in the texture
    bool ready = false;

    ~state_t() {
      close();
      let_go_of_texture();
    }

    bool open() const { return !decoder.isUndefined() && decoder["state"].as<std::string>() == "configured"; }

    void drop_pending() {
      if (!pending.isUndefined()) {
        pending.call<void>("close");
        pending = val::undefined();
      }
    }
    void close() {
      ++generation;
      configuring = false;
      waiting.clear();
      drop_pending();
      if (!decoder.isUndefined()) {
        if (decoder["state"].as<std::string>() != "closed") {
          decoder.call<void>("close");
        }
        decoder = val::undefined();
      }
      kind.clear();
      codec.clear();
    }
    void free_old() {
      if (old_view) {
        wgpuTextureViewRelease(old_view);
      }
      if (old_texture) {
        wgpuTextureDestroy(old_texture);
        wgpuTextureRelease(old_texture);
      }
      old_view = nullptr;
      old_texture = nullptr;
    }
    // what is drawn stays as it is
    void end_picture() {
      fan_web_js_picture_end(id);
      ready = false;
    }
    void replace_texture() {
      end_picture();
      free_old();
      old_view = std::exchange(view, nullptr);
      old_texture = std::exchange(texture, nullptr);
      old_until = frames + 2; // the second picture in the new one: the first is being drawn by then
      size = {0, 0};
    }
    // whoever still draws it keeps it alive, it goes with the last of them
    void let_go_of_texture() {
      end_picture();
      free_old();
      if (view) {
        wgpuTextureViewRelease(view);
      }
      if (texture) {
        wgpuTextureRelease(texture);
      }
      view = nullptr;
      texture = nullptr;
      size = {0, 0};
    }
    void need_key() {
      wait_key = true;
      want_key = true;
    }

    bool submit(std::span<const std::uint8_t> data, bool keyframe, std::uint64_t number) {
      // a slow machine skips to the next keyframe instead of falling behind
      debug.queue = decoder["decodeQueueSize"].as<int>();
      debug.queue_peak = std::max(debug.queue_peak, debug.queue);
      if (debug.queue > 8) {
        ++debug.skipped_full;
        need_key();
        return false;
      }
      val init = val::object();
      init.set("type", keyframe ? "key" : "delta");
      ++debug.given;
      given.push_back({timestamp, emscripten_get_now(), number});
      if (given.size() > 256) {
        given.pop_front();
      }
      init.set("timestamp", timestamp++);
      // a view of the wasm memory: the chunk copies it before the call returns
      init.set("data", emscripten::typed_memory_view(data.size(), data.data()));
      decoder.call<void>("decode", global("EncodedVideoChunk").new_(init));
      return true;
    }

    // Takes a reference of its own: the decoder can be gone when the browser answers
    static val configure(std::shared_ptr<state_t> self, std::string kind) {
      const int generation = self->generation;
      val config = val::undefined();
      std::string found;
      for (const auto& name : self->stream.names) {
        // The graphics card's decoder when there is one, else whatever the browser has. Where the pictures are copied out of
        // the browser the processor's first: fetching them back from the card takes far longer than decoding
        for (const char* hardware : {fan_web_js_picture_unsafe() ? "prefer-software" : "prefer-hardware", "no-preference"}) {
          val c = val::object();
          c.set("codec", name);
          c.set("optimizeForLatency", true);
          if (self->stream.size.x) {
            c.set("codedWidth", self->stream.size.x);
            c.set("codedHeight", self->stream.size.y);
          }
          c.set("hardwareAcceleration", hardware);
          val answer = co_await global("VideoDecoder").call<val>("isConfigSupported", c);
          if (self->generation != generation) {
            co_return val::undefined();
          }
          if (answer["supported"].as<bool>()) {
            config = c;
            self->debug.hardware = std::string_view(hardware) == "prefer-hardware";
            found = name;
            break;
          }
        }
        if (!config.isUndefined()) {
          break;
        }
      }
      self->configuring = false;
      if (config.isUndefined()) {
        self->error = "this browser can't decode " + kind;
        self->failed_kind = kind;
        self->waiting.clear();
        co_return val::undefined();
      }
      val init = val::object();
      init.set("output", val::module_property("fan_web_video_output").call<val>("bind", val::null(), self->id, generation));
      init.set("error", val::module_property("fan_web_video_error").call<val>("bind", val::null(), self->id, generation));
      self->decoder = global("VideoDecoder").new_(init);
      self->decoder.call<void>("configure", config);
      self->kind = kind;
      self->codec = found;
      self->error.clear();
      auto waiting = std::move(self->waiting);
      self->waiting.clear();
      for (auto& p : waiting) {
        if (!self->wait_key) {
          self->submit(p.data, p.keyframe, p.number);
        }
      }
      co_return val::undefined();
    }
  };

  static std::shared_ptr<video_decoder_t::state_t> find_state(int id, int generation) {
    auto found = states.find(id);
    auto s = found == states.end() ? nullptr : found->second.lock();
    return s && s->generation == generation ? s : nullptr;
  }

  static void on_output(int id, int generation, val frame) {
    auto s = find_state(id, generation);
    if (!s) {
      frame.call<void>("close");
      return;
    }
    f64_t of = frame["timestamp"].as<f64_t>();
    while (!s->given.empty() && s->given.front().timestamp <= of) {
      if (s->given.front().timestamp == of) {
        s->debug.slowest_ms = std::max(s->debug.slowest_ms, emscripten_get_now() - s->given.front().when);
        s->picture_number = s->given.front().number;
      }
      s->given.pop_front();
    }
    ++s->debug.pictures;
    // only the newest picture is shown, one that was not drawn in time gives its memory back at once
    s->drop_pending();
    if (s->on_picture && *s->on_picture) {
      (*s->on_picture)(frame.as_handle());
    }
    s->pending = frame;
  }
  static void on_error(int id, int generation, val e) {
    if (auto s = find_state(id, generation)) {
      std::string message = e["message"].as<std::string>();
      ++s->debug.errors;
      s->given.clear();
      s->close();
      s->error = message;
      s->need_key();
    }
  }

  std::string detect_codec(std::span<const std::uint8_t> p) {
    if (!has_start_code(p)) {
      return av1_sequence_header(p).empty() ? "" : "av1";
    }
    nal_reader_t nals {p};
    for (auto n = nals.next(); !n.empty(); n = nals.next()) {
      int hevc = (n[0] >> 1) & 0x3f;
      // VPS, SPS and PPS of HEVC: their second byte is the layer and temporal id, always 1 in a plain stream
      if (hevc >= 32 && hevc <= 34 && !(n[0] & 0x81) && n[1] == 1) {
        return "hevc";
      }
      if ((n[0] & 0x1f) == 7) {
        return "h264";
      }
    }
    return "";
  }

  video_decoder_t::video_decoder_t() : state(std::make_shared<state_t>()) {
    state->id = next_id++;
    state->on_picture = &on_picture;
    states[state->id] = state;
  }
  video_decoder_t::~video_decoder_t() {
    states.erase(state->id);
    state->on_picture = nullptr;
    state->close();
  }

  bool video_decoder_t::supported() { return !global("VideoDecoder").isUndefined(); }

  bool video_decoder_t::decode(std::span<const std::uint8_t> packet, bool keyframe, std::uint64_t number) {
    auto& s = *state;
    if (packet.empty() || !supported()) {
      return false;
    }
    // a packet marked as a keyframe that starts no stream is played on like the others, decoding can't begin with it
    std::string kind = keyframe ? detect_codec(packet) : std::string();
    keyframe = !kind.empty();
    if (keyframe) {
      if (kind == s.failed_kind) {
        return false;
      }
      if (!s.configuring) {
        auto stream = read_stream(kind, packet);
        if (kind != s.kind || !s.open() || stream != s.stream) {
          s.close();
          s.configuring = true;
          s.failed_kind.clear();
          s.stream = std::move(stream);
          state_t::configure(state, kind);
        }
      }
      s.wait_key = false;
    }
    if (s.wait_key) {
      ++s.debug.skipped_key;
      return false;
    }
    if (s.configuring) {
      s.waiting.push_back({{packet.begin(), packet.end()}, keyframe, number});
      return true;
    }
    if (s.open()) {
      return s.submit(packet, keyframe, number);
    }
    s.need_key();
    return false;
  }

  bool video_decoder_t::update(WGPUDevice device, bool srgb) {
    auto& s = *state;
    auto arrived = [&] {
      bool done = fan_web_js_picture_done(s.id);
      s.ready |= done;
      s.frames += done;
      if (s.old_texture && s.frames >= s.old_until) {
        s.free_old();
      }
      if (done && s.texture) {
        fan_web_js_watch_open();
        fan_web_js_picture_watch(s.id, device, s.texture);
      }
      return done;
    };
    bool shown = arrived();
    if (s.pending.isUndefined()) {
      return shown;
    }
    val frame = s.pending;
    fan::vec2ui size(frame["displayWidth"].as<std::uint32_t>(), frame["displayHeight"].as<std::uint32_t>());
    if (size != s.size) {
      s.replace_texture();
      WGPUTextureDescriptor desc = {};
      desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | WGPUTextureUsage_RenderAttachment;
      desc.dimension = WGPUTextureDimension_2D;
      desc.size = {size.x, size.y, 1};
      desc.format = WGPUTextureFormat_RGBA8Unorm;
      desc.mipLevelCount = 1;
      desc.sampleCount = 1;
      WGPUTextureFormat linear = WGPUTextureFormat_RGBA8UnormSrgb;
      desc.viewFormatCount = 1;
      desc.viewFormats = &linear;
      s.texture = wgpuDeviceCreateTexture(device, &desc);
      WGPUTextureViewDescriptor view = {};
      view.format = srgb ? linear : desc.format;
      view.dimension = WGPUTextureViewDimension_2D;
      view.mipLevelCount = 1;
      view.arrayLayerCount = 1;
      view.aspect = WGPUTextureAspect_All;
      s.view = wgpuTextureCreateView(s.texture, &view);
      s.size = size;
    }
    int way = fan_web_js_picture(s.id, device, s.texture, frame.as_handle(), (int)size.x, (int)size.y,
      fan_web_js_picture_unsafe());
    if (way < 0) {
      // still busy with the last one: it waits, or a newer one takes its place
      return shown;
    }
    s.pending = val::undefined();
    s.debug.way = way;
    return arrived() || shown;
  }

  void video_decoder_t::reset() {
    state->close();
    state->end_picture(); // the texture stays: it is drawn until the next picture, which goes into the same one
    state->wait_key = true;
    state->want_key = false;
    state->failed_kind.clear();
    state->error.clear();
  }

  bool video_decoder_t::take_keyframe_request() { return std::exchange(state->want_key, false); }
  WGPUTextureView video_decoder_t::view() const { return state->ready ? state->view : nullptr; }
  fan::vec2ui video_decoder_t::size() const { return state->size; }
  std::uint64_t video_decoder_t::picture_number() const { return state->picture_number; }
  std::uint64_t video_decoder_t::frames() const { return state->frames; }
  std::string video_decoder_t::codec() const { return state->codec; }
  std::string video_decoder_t::error() const { return state->error; }
  video_decoder_t::debug_t video_decoder_t::take_debug() {
    auto out = state->debug;
    if (char* text = fan_web_js_picture_flashes(state->id)) {
      out.flashes = text;
      std::free(text);
    }
    state->debug.queue_peak = state->debug.queue;
    state->debug.slowest_ms = 0;
    return out;
  }
}

EMSCRIPTEN_BINDINGS(fan_web_video) {
  emscripten::function("fan_web_video_output", &fan::web::on_output);
  emscripten::function("fan_web_video_error", &fan::web::on_error);
}

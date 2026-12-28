module;

#if defined(__EMSCRIPTEN__)
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <emscripten.h>
#include <webgpu/webgpu.h>
#endif

module fan.graphics.gui.core;

import std;

namespace fan::graphics::gui::core {

#if defined(__EMSCRIPTEN__)

  // gui.vert and gui.frag in WebGPU's language: change them together
  static const char shader[] = R"(
struct screen_t { scale: vec2f, offset: vec2f };
@group(0) @binding(0) var<uniform> screen: screen_t;
@group(0) @binding(1) var smooth_: sampler;
@group(1) @binding(0) var picture: texture_2d<f32>;

struct corner_t {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
  @location(1) uv: vec2f,
  @location(2) local: vec2f,
  @location(3) @interpolate(flat) data: vec4f,
  @location(4) @interpolate(flat) kind: u32,
};

@vertex
fn vertex(@builtin(vertex_index) i: u32, @location(0) a: vec4f, @location(1) b: vec4f, @location(2) u: vec4f, @location(3) c: vec4u) -> corner_t {
  let right = (i & 1u) != 0u;
  let low = (i & 2u) != 0u;
  var pos: vec2f;
  var o: corner_t;
  o.color = unpack4x8unorm(c.x);
  o.uv = vec2f(0.0);
  o.local = vec2f(0.0);
  o.data = vec4f(0.0);
  o.kind = c.w;
  switch (c.w & 15u) {
    case 1u, 5u, 6u: {
      let half_size = (a.zw - a.xy) * 0.5;
      let grow = select(1.0 + b.y * 0.5, 0.0, (c.w & 15u) >= 5u);
      o.local = vec2f(select(-1.0, 1.0, right), select(-1.0, 1.0, low)) * (half_size + grow);
      pos = (a.xy + a.zw) * 0.5 + o.local;
      o.uv = vec2f(select(u.x, u.z, right), select(u.y, u.w, low));
      o.data = vec4f(half_size, b.xy);
    }
    case 2u: {
      pos = select(select(a.xy, a.zw, right), select(b.xy, b.zw, right), low);
      if (low) { o.color = unpack4x8unorm(c.y); }
      o.local.x = select(-u.x, u.x, right);
      o.data.x = u.y;
    }
    case 3u: {
      pos = select(select(b.xy, a.zw, i == 1u), a.xy, i == 0u);
      o.uv = select(select(u.zw, u.xy, i == 1u), b.zw, i == 0u);
      o.color = unpack4x8unorm(select(select(c.z, c.y, i == 1u), c.x, i == 0u));
    }
    case 4u: {
      pos = select(select(a.xy, a.zw, right), select(b.xy, b.zw, right), low);
      o.uv = vec2f(select(u.x, u.z, right), select(u.y, u.w, low));
    }
    default: {
      pos = vec2f(select(a.x, a.z, right), select(a.y, a.w, low));
    }
  }
  o.position = vec4f(pos * screen.scale + screen.offset, 0.0, 1.0);
  return o;
}

fn correct(a: vec3f, color: vec3f) -> vec3f {
  let g = vec3f(1.0 / 1.8);
  let light = clamp(dot(color, vec3f(0.30, 0.59, 0.11)), 0.0, 1.0);
  return mix(1.0 - pow(1.0 - a, g), pow(a, g), light);
}
fn box_edge(o: corner_t) -> f32 {
  let corner = select(0u, 1u, o.local.x > 0.0) + select(0u, 2u, o.local.y > 0.0);
  let radius = select(0.0, o.data.z, ((o.kind >> (8u + corner)) & 1u) != 0u);
  let q = abs(o.local) - o.data.xy + radius;
  return select(length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - radius, max(q.x, q.y), radius == 0.0);
}
fn texel(o: corner_t) -> vec4f {
  let letter = (o.kind & 32u) != 0u;
  return textureSample(picture, smooth_, select(o.uv, o.uv / vec2f(textureDimensions(picture)), letter));
}
fn covered(o: corner_t) -> vec4f {
  var c = o.color;
  let shape = o.kind & 15u;
  if (shape == 1u) {
    let d = box_edge(o);
    c.a *= clamp(0.5 - select(d, abs(d) - o.data.w * 0.5, o.data.w > 0.0), 0.0, 1.0);
  }
  else if (shape == 2u) { c.a *= clamp(o.data.x + 0.5 - abs(o.local.x), 0.0, 1.0); }
  else if (shape == 6u) { c.a *= 1.0 - smoothstep(0.33, 1.0, length(o.local / o.data.xy)); }
  else if (shape == 5u) { c.a *= clamp(0.5 - box_edge(o), 0.0, 1.0); }
  return c;
}
fn textured(kind: u32, c: vec4f, t: vec4f) -> vec4f {
  if ((kind & 160u) == 32u) { return vec4f(c.rgb, c.a * t.a); }
  if ((kind & 16u) != 0u) { return c * t; }
  return c;
}
)";
  static const char shader_plain[] = R"(
@fragment
fn fragment(o: corner_t) -> @location(0) vec4f {
  let t = texel(o);
  return textured(o.kind, covered(o), t);
}
)";
  static const char shader_subpixel[] = R"(
struct out_t { @location(0) @blend_src(0) color: vec4f, @location(0) @blend_src(1) blend: vec4f };
@fragment
fn fragment(o: corner_t) -> out_t {
  let t = texel(o);
  let c = covered(o);
  var out: out_t;
  if ((o.kind & 160u) == 32u && t.a <= 0.5 / 255.0) {
    var cover = clamp(t.rgb, vec3f(0.0), vec3f(1.0));
    if ((o.kind & 64u) != 0u) { cover = vec3f((cover.r + cover.g + cover.b) / 3.0); }
    cover = correct(cover, c.rgb) * c.a;
    let most = max(cover.r, max(cover.g, cover.b));
    out.color = vec4f(c.rgb, most);
    out.blend = vec4f(cover, most);
    return out;
  }
  out.color = textured(o.kind, c, t);
  out.blend = vec4f(out.color.a);
  return out;
}
)";

  EM_JS(int, fan_wgpu_dual_source, (WGPUDevice device),
    { return WebGPU.mgrDevice.get(device).features.has('dual-source-blending') ? 1 : 0; });
  // by hand: emscripten's webgpu.h has no name for the blend factors of a second colour
  EM_JS(WGPURenderPipeline, fan_wgpu_gui_pipeline,
    (WGPUDevice id, WGPUPipelineLayout layout, const char* code, int format, int subpixel), {
      const device = WebGPU.mgrDevice.get(id);
      const module = device.createShaderModule({code : UTF8ToString(code)});
      return WebGPU.mgrRenderPipeline.create(device.createRenderPipeline({
        layout : WebGPU.mgrPipelineLayout.get(layout),
        vertex : {
          module,
          entryPoint : 'vertex',
          buffers : [ {
            arrayStride : 64,
            stepMode : 'instance',
            attributes : [
              {format : 'float32x4', offset : 0, shaderLocation : 0}, {format : 'float32x4', offset : 16, shaderLocation : 1},
              {format : 'float32x4', offset : 32, shaderLocation : 2}, {format : 'uint32x4', offset : 48, shaderLocation : 3}
            ]
          } ]
        },
        primitive : {topology : 'triangle-strip'},
        fragment : {
          module,
          entryPoint : 'fragment',
          targets : [ {
            format : WebGPU.TextureFormat[format],
            blend : {
              color : {
                operation : 'add',
                srcFactor : subpixel ? 'src1' : 'src-alpha',
                dstFactor : subpixel ? 'one-minus-src1' : 'one-minus-src-alpha'
              },
              alpha :
                {operation : 'add', srcFactor : 'one', dstFactor : subpixel ? 'one-minus-src1-alpha' : 'one-minus-src-alpha'}
            }
          } ]
        }
      }));
    });
  static_assert(sizeof(draw_shape_t) == 64, "the layout in fan_wgpu_gui_pipeline");

  static struct wgpu_state_t {
    WGPUDevice device;
    WGPUQueue queue;
    WGPURenderPipeline pipeline;
    WGPUBindGroupLayout picture_layout;
    WGPUBuffer screen, shapes;
    int shapes_most;
    WGPUBindGroup common, letters;
    WGPUTexture atlas;
    WGPUTextureView atlas_view;
    int atlas_height;
    storage_t pictures; // bind groups by texture view
    vector_t<draw_shape_t> all;
  } w;

  static const texture_id_t letters_id = (texture_id_t)1; // stays when the atlas grows: shapes of this frame name it already

  static bool dual_source = false;
  void wgpu_check(WGPUDevice device) { dual_source = fan_wgpu_dual_source(device) != 0; }
  bool wgpu_has_subpixel_text() { return dual_source; }

  static WGPUBindGroup bind_picture(WGPUTextureView view) {
    WGPUBindGroupEntry entry = {};
    entry.textureView = view;
    WGPUBindGroupDescriptor desc = {};
    desc.layout = w.picture_layout;
    desc.entryCount = 1;
    desc.entries = &entry;
    return wgpuDeviceCreateBindGroup(w.device, &desc);
  }

  static void make_atlas(int width, int height) {
    if (w.atlas) {
      wgpuBindGroupRelease(w.letters);
      wgpuTextureViewRelease(w.atlas_view);
      wgpuTextureRelease(w.atlas);
    }
    WGPUTextureDescriptor desc = {};
    desc.dimension = WGPUTextureDimension_2D;
    desc.size = {(uint32_t)width, (uint32_t)height, 1};
    desc.sampleCount = desc.mipLevelCount = 1;
    desc.format = WGPUTextureFormat_RGBA8Unorm;
    desc.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    w.atlas = wgpuDeviceCreateTexture(w.device, &desc);
    w.atlas_view = wgpuTextureCreateView(w.atlas, NULL);
    w.letters = bind_picture(w.atlas_view);
  }

  static void update_atlas() // what is new in it
  {
    font_atlas_t* atlas = get_io().Fonts;
    if (atlas->height == 0) { return; }
    if (atlas->height != w.atlas_height) {
      make_atlas(font_atlas_t::width, atlas->height);
      w.atlas_height = atlas->height;
      atlas->dirty_min_x = atlas->dirty_min_y = 0;
      atlas->dirty_max_x = font_atlas_t::width;
      atlas->dirty_max_y = atlas->height;
    }
    const int x = atlas->dirty_min_x, y = atlas->dirty_min_y, width = atlas->dirty_max_x - x, height = atlas->dirty_max_y - y;
    if (width <= 0 || height <= 0) { return; }
    WGPUImageCopyTexture to = {};
    to.texture = w.atlas;
    to.origin = {(uint32_t)x, (uint32_t)y, 0};
    to.aspect = WGPUTextureAspect_All;
    WGPUTextureDataLayout layout = {};
    layout.bytesPerRow = font_atlas_t::width * 4;
    layout.rowsPerImage = height;
    const WGPUExtent3D size = {(uint32_t)width, (uint32_t)height, 1};
    const size_t bytes = ((size_t)(height - 1) * font_atlas_t::width + width) * 4;
    wgpuQueueWriteTexture(w.queue, &to, atlas->pixels + (size_t)y * font_atlas_t::width + x, bytes, &layout, &size);
    atlas->dirty_min_x = atlas->dirty_min_y = atlas->dirty_max_x = atlas->dirty_max_y = 0;
  }

  static WGPUBuffer make_buffer(int size, WGPUBufferUsageFlags usage) {
    WGPUBufferDescriptor desc = {};
    desc.size = size;
    desc.usage = usage | WGPUBufferUsage_CopyDst;
    return wgpuDeviceCreateBuffer(w.device, &desc);
  }

  void wgpu_init(WGPUDevice device, WGPUTextureFormat target) {
    w.device = device;
    w.queue = wgpuDeviceGetQueue(device);

    WGPUBindGroupLayoutEntry common[2] = {};
    common[0].visibility = WGPUShaderStage_Vertex;
    common[0].buffer.type = WGPUBufferBindingType_Uniform;
    common[1].binding = 1;
    common[1].visibility = WGPUShaderStage_Fragment;
    common[1].sampler.type = WGPUSamplerBindingType_Filtering;
    WGPUBindGroupLayoutEntry picture = {};
    picture.visibility = WGPUShaderStage_Fragment;
    picture.texture.sampleType = WGPUTextureSampleType_Float;
    picture.texture.viewDimension = WGPUTextureViewDimension_2D;
    WGPUBindGroupLayoutDescriptor desc = {};
    desc.entryCount = 2;
    desc.entries = common;
    WGPUBindGroupLayout layouts[2];
    layouts[0] = wgpuDeviceCreateBindGroupLayout(device, &desc);
    desc.entryCount = 1;
    desc.entries = &picture;
    layouts[1] = w.picture_layout = wgpuDeviceCreateBindGroupLayout(device, &desc);
    WGPUPipelineLayoutDescriptor layout_desc = {};
    layout_desc.bindGroupLayoutCount = 2;
    layout_desc.bindGroupLayouts = layouts;
    WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(device, &layout_desc);

    const bool subpixel = dual_source;
    vector_t<char> code;
    append_f(
      &code, "%s%s%s", subpixel ? "enable dual_source_blending;\n" : "", shader, subpixel ? shader_subpixel : shader_plain);
    code.push_back(0);
    w.pipeline = fan_wgpu_gui_pipeline(device, layout, code.data, (int)target, subpixel);
    wgpuPipelineLayoutRelease(layout);

    WGPUSamplerDescriptor sampler_desc = {};
    sampler_desc.minFilter = sampler_desc.magFilter = WGPUFilterMode_Linear;
    sampler_desc.mipmapFilter = WGPUMipmapFilterMode_Linear;
    sampler_desc.addressModeU = sampler_desc.addressModeV = sampler_desc.addressModeW = WGPUAddressMode_ClampToEdge;
    sampler_desc.lodMaxClamp = 32.0f;
    sampler_desc.maxAnisotropy = 1;
    WGPUSampler sampler = wgpuDeviceCreateSampler(device, &sampler_desc);
    w.screen = make_buffer(16, WGPUBufferUsage_Uniform);
    WGPUBindGroupEntry entries[2] = {};
    entries[0].buffer = w.screen;
    entries[0].size = 16;
    entries[1].binding = 1;
    entries[1].sampler = sampler;
    WGPUBindGroupDescriptor group = {};
    group.layout = layouts[0];
    group.entryCount = 2;
    group.entries = entries;
    w.common = wgpuDeviceCreateBindGroup(device, &group);
    wgpuSamplerRelease(sampler);
    wgpuBindGroupLayoutRelease(layouts[0]);

    make_atlas(1, 1);
    get_io().Fonts->set_tex_id(letters_id);
    get_io().BackendFlags |= backend_flags_renderer_has_vtx_offset;
  }

  void wgpu_shutdown() {
    for (auto& p : w.pictures.data) { wgpuBindGroupRelease((WGPUBindGroup)p.P); }
    wgpuBindGroupRelease(w.letters);
    wgpuTextureViewRelease(w.atlas_view);
    wgpuTextureRelease(w.atlas);
    wgpuBindGroupRelease(w.common);
    wgpuBufferRelease(w.screen);
    if (w.shapes) { wgpuBufferRelease(w.shapes); }
    wgpuRenderPipelineRelease(w.pipeline);
    wgpuBindGroupLayoutRelease(w.picture_layout);
    wgpuQueueRelease(w.queue);
    w.~wgpu_state_t();
    std::construct_at(&w);
  }

  void wgpu_render(draw_data_t* data, WGPURenderPassEncoder pass) {
    const fan::vec2 scale = data->framebuffer_scale, off = data->display_pos;
    const float width = data->DisplaySize.x * scale.x, height = data->DisplaySize.y * scale.y;
    if (width < 1.0f || height < 1.0f || data->total_shapes == 0) { return; }
    update_atlas();
    if (w.shapes_most < data->total_shapes) {
      if (w.shapes) {
        wgpuBufferRelease(w.shapes); // the browser keeps it until the frames before are done
      }
      w.shapes_most = data->total_shapes + data->total_shapes / 2 + 1024;
      w.shapes = make_buffer(w.shapes_most * (int)sizeof(draw_shape_t), WGPUBufferUsage_Vertex);
    }
    w.all.resize(0);
    w.all.reserve(data->total_shapes);
    for (draw_list_t* list : data->cmd_lists) {
      const int at = w.all.size;
      w.all.resize(at + list->shapes.size);
      if (list->shapes.size) { memcpy((void*)(w.all.data + at), list->shapes.data, (size_t)list->shapes.size_in_bytes()); }
      // On a zoomed page a letter's place falls between the screen's pixels and it would be blurred over them: one made
      // for this zoom is moved to whole pixels, resized ones stay
      if (scale.x != 1.0f || scale.y != 1.0f) {
        for (int i = at; i < w.all.size; ++i) {
          draw_shape_t& shape = w.all[i];
          if ((shape.kind & (draw_shape_kind_mask | draw_shape_letter)) != (draw_shape_image | draw_shape_letter)) { continue; }
          if (shape.p[1].y != shape.p[0].y || shape.p[2].x != shape.p[0].x) { continue; } // turned
          const fan::vec2 size(shape.uv.z - shape.uv.x, shape.uv.w - shape.uv.y);
          const fan::vec2 from((shape.p[0].x - off.x) * scale.x, (shape.p[0].y - off.y) * scale.y);
          const fan::vec2 to((shape.p[3].x - off.x) * scale.x, (shape.p[3].y - off.y) * scale.y);
          if (std::fabs(to.x - from.x - size.x) > 0.1f || std::fabs(to.y - from.y - size.y) > 0.1f) { continue; }
          const fan::vec2 pixel(std::floor(from.x + 0.5f), std::floor(from.y + 0.5f));
          const float x0 = pixel.x / scale.x + off.x, x1 = (pixel.x + size.x) / scale.x + off.x;
          const float y0 = pixel.y / scale.y + off.y, y1 = (pixel.y + size.y) / scale.y + off.y;
          shape.p[0] = fan::vec2(x0, y0);
          shape.p[1] = fan::vec2(x1, y0);
          shape.p[2] = fan::vec2(x0, y1);
          shape.p[3] = fan::vec2(x1, y1);
        }
      }
    }
    wgpuQueueWriteBuffer(w.queue, w.shapes, 0, w.all.data, (size_t)w.all.size * sizeof(draw_shape_t));
    const float screen[4] = {2.0f / data->DisplaySize.x, -2.0f / data->DisplaySize.y, -1.0f - off.x * 2.0f / data->DisplaySize.x,
      1.0f + off.y * 2.0f / data->DisplaySize.y};
    wgpuQueueWriteBuffer(w.queue, w.screen, 0, screen, sizeof(screen));

    WGPUBindGroup bound = NULL;
    auto begin = [&] {
      wgpuRenderPassEncoderSetViewport(pass, 0, 0, width, height, 0, 1);
      wgpuRenderPassEncoderSetPipeline(pass, w.pipeline);
      wgpuRenderPassEncoderSetVertexBuffer(pass, 0, w.shapes, 0, (uint64_t)w.all.size * sizeof(draw_shape_t));
      wgpuRenderPassEncoderSetBindGroup(pass, 0, w.common, 0, NULL);
      bound = NULL;
    };
    begin();
    int first = 0;
    for (draw_list_t* list : data->cmd_lists) {
      for (const draw_cmd_t& cmd : list->cmd_buffer) {
        if (cmd.user_callback) {
          if (cmd.user_callback != draw_callback_reset_render_state) { cmd.user_callback(list, &cmd); }
          begin();
          continue;
        }
        // edges are rounded, not sizes: on a zoomed page a clip ended a row before the next began, a line through the window
        const uint32_t x0 = (uint32_t)(clamp_of((cmd.clip_rect.x - off.x) * scale.x, 0.0f, width) + 0.5f),
                       y0 = (uint32_t)(clamp_of((cmd.clip_rect.y - off.y) * scale.y, 0.0f, height) + 0.5f);
        const uint32_t x1 = (uint32_t)min_of(clamp_of((cmd.clip_rect.z - off.x) * scale.x, 0.0f, width) + 0.5f, floor(width)),
                       y1 = (uint32_t)min_of(clamp_of((cmd.clip_rect.w - off.y) * scale.y, 0.0f, height) + 0.5f, floor(height));
        if (x1 <= x0 || y1 <= y0) { continue; }
        WGPUBindGroup picture = w.letters;
        const texture_id_t id = cmd.get_tex_id();
        if (id != letters_id && id != 0) {
          void** known = w.pictures.get_void_ptr_ref(hash_data(&id, sizeof(id)), NULL);
          if (!*known) { *known = bind_picture((WGPUTextureView)id); }
          picture = (WGPUBindGroup)*known;
        }
        if (picture != bound) { wgpuRenderPassEncoderSetBindGroup(pass, 1, picture, 0, NULL); }
        bound = picture;
        wgpuRenderPassEncoderSetScissorRect(pass, x0, y0, x1 - x0, y1 - y0);
        wgpuRenderPassEncoderDraw(pass, 4, cmd.elem_count, 0, first + cmd.first_shape);
      }
      first += list->shapes.size;
    }
  }
#endif
}
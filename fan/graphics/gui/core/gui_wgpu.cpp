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

#if defined(__EMSCRIPTEN__)

// gui.vert and gui.frag in WebGPU's language: change them together
static const char shader[] = R"(
struct Screen { scale: vec2f, offset: vec2f };
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var smooth_: sampler;
@group(1) @binding(0) var picture: texture_2d<f32>;

struct Corner {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
  @location(1) uv: vec2f,
  @location(2) local: vec2f,
  @location(3) @interpolate(flat) data: vec4f,
  @location(4) @interpolate(flat) kind: u32,
};

@vertex
fn vertex(@builtin(vertex_index) i: u32, @location(0) a: vec4f, @location(1) b: vec4f, @location(2) u: vec4f, @location(3) c: vec4u) -> Corner {
  let right = (i & 1u) != 0u;
  let low = (i & 2u) != 0u;
  var pos: vec2f;
  var o: Corner;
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
fn box_edge(o: Corner) -> f32 {
  let corner = select(0u, 1u, o.local.x > 0.0) + select(0u, 2u, o.local.y > 0.0);
  let radius = select(0.0, o.data.z, ((o.kind >> (8u + corner)) & 1u) != 0u);
  let q = abs(o.local) - o.data.xy + radius;
  return select(length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - radius, max(q.x, q.y), radius == 0.0);
}
fn texel(o: Corner) -> vec4f {
  let letter = (o.kind & 32u) != 0u;
  return textureSample(picture, smooth_, select(o.uv, o.uv / vec2f(textureDimensions(picture)), letter));
}
fn covered(o: Corner) -> vec4f {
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
fn fragment(o: Corner) -> @location(0) vec4f {
  let t = texel(o);
  return textured(o.kind, covered(o), t);
}
)";
static const char shader_subpixel[] = R"(
struct Out { @location(0) @blend_src(0) color: vec4f, @location(0) @blend_src(1) blend: vec4f };
@fragment
fn fragment(o: Corner) -> Out {
  let t = texel(o);
  let c = covered(o);
  var out: Out;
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

EM_JS(int, fan_wgpu_dual_source, (WGPUDevice device), {
    return WebGPU.mgrDevice.get(device).features.has('dual-source-blending') ? 1 : 0;
});
// by hand: emscripten's webgpu.h has no name for the blend factors of a second colour
EM_JS(WGPURenderPipeline, fan_wgpu_gui_pipeline, (WGPUDevice id, WGPUPipelineLayout layout, const char* code, int format, int subpixel), {
    const device = WebGPU.mgrDevice.get(id);
    const module = device.createShaderModule({ code: UTF8ToString(code) });
    return WebGPU.mgrRenderPipeline.create(device.createRenderPipeline({
        layout: WebGPU.mgrPipelineLayout.get(layout),
        vertex: { module, entryPoint: 'vertex', buffers: [{ arrayStride: 64, stepMode: 'instance', attributes: [
            { format: 'float32x4', offset: 0, shaderLocation: 0 }, { format: 'float32x4', offset: 16, shaderLocation: 1 },
            { format: 'float32x4', offset: 32, shaderLocation: 2 }, { format: 'uint32x4', offset: 48, shaderLocation: 3 }] }] },
        primitive: { topology: 'triangle-strip' },
        fragment: { module, entryPoint: 'fragment', targets: [{ format: WebGPU.TextureFormat[format], blend: {
            color: { operation: 'add', srcFactor: subpixel ? 'src1' : 'src-alpha', dstFactor: subpixel ? 'one-minus-src1' : 'one-minus-src-alpha' },
            alpha: { operation: 'add', srcFactor: 'one', dstFactor: subpixel ? 'one-minus-src1-alpha' : 'one-minus-src-alpha' } } }] }
    }));
});
static_assert(sizeof(ImDrawShape) == 64, "the layout in fan_wgpu_gui_pipeline");

static struct WgpuState
{
    WGPUDevice          Device;
    WGPUQueue           Queue;
    WGPURenderPipeline  Pipeline;
    WGPUBindGroupLayout PictureLayout;
    WGPUBuffer          Screen, Shapes;
    int                 ShapesMost;
    WGPUBindGroup       Common, Letters;
    WGPUTexture         Atlas;
    WGPUTextureView     AtlasView;
    int                 AtlasHeight;
    ImGuiStorage        Pictures;           // bind groups by texture view
    ImVector<ImDrawShape> All;
} w;

static const ImTextureID letters_id = (ImTextureID)1;       // stays when the atlas grows: shapes of this frame name it already

static bool dual_source = false;
void GuiWgpuCheck(WGPUDevice device) { dual_source = fan_wgpu_dual_source(device) != 0; }
bool GuiWgpuHasSubpixelText() { return dual_source; }

static WGPUBindGroup bind_picture(WGPUTextureView view)
{
    WGPUBindGroupEntry entry = {};
    entry.textureView = view;
    WGPUBindGroupDescriptor desc = {};
    desc.layout = w.PictureLayout;
    desc.entryCount = 1;
    desc.entries = &entry;
    return wgpuDeviceCreateBindGroup(w.Device, &desc);
}

static void make_atlas(int width, int height)
{
    if (w.Atlas)
    {
        wgpuBindGroupRelease(w.Letters);
        wgpuTextureViewRelease(w.AtlasView);
        wgpuTextureRelease(w.Atlas);
    }
    WGPUTextureDescriptor desc = {};
    desc.dimension = WGPUTextureDimension_2D;
    desc.size = { (uint32_t)width, (uint32_t)height, 1 };
    desc.sampleCount = desc.mipLevelCount = 1;
    desc.format = WGPUTextureFormat_RGBA8Unorm;
    desc.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    w.Atlas = wgpuDeviceCreateTexture(w.Device, &desc);
    w.AtlasView = wgpuTextureCreateView(w.Atlas, NULL);
    w.Letters = bind_picture(w.AtlasView);
}

static void update_atlas()      // what is new in it
{
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    if (atlas->Height == 0)
        return;
    if (atlas->Height != w.AtlasHeight)
    {
        make_atlas(ImFontAtlas::Width, atlas->Height);
        w.AtlasHeight = atlas->Height;
        atlas->DirtyMinX = atlas->DirtyMinY = 0;
        atlas->DirtyMaxX = ImFontAtlas::Width;
        atlas->DirtyMaxY = atlas->Height;
    }
    const int x = atlas->DirtyMinX, y = atlas->DirtyMinY, width = atlas->DirtyMaxX - x, height = atlas->DirtyMaxY - y;
    if (width <= 0 || height <= 0)
        return;
    WGPUImageCopyTexture to = {};
    to.texture = w.Atlas;
    to.origin = { (uint32_t)x, (uint32_t)y, 0 };
    to.aspect = WGPUTextureAspect_All;
    WGPUTextureDataLayout layout = {};
    layout.bytesPerRow = ImFontAtlas::Width * 4;
    layout.rowsPerImage = height;
    const WGPUExtent3D size = { (uint32_t)width, (uint32_t)height, 1 };
    const size_t bytes = ((size_t)(height - 1) * ImFontAtlas::Width + width) * 4;
    wgpuQueueWriteTexture(w.Queue, &to, atlas->Pixels + (size_t)y * ImFontAtlas::Width + x, bytes, &layout, &size);
    atlas->DirtyMinX = atlas->DirtyMinY = atlas->DirtyMaxX = atlas->DirtyMaxY = 0;
}

static WGPUBuffer make_buffer(int size, WGPUBufferUsageFlags usage)
{
    WGPUBufferDescriptor desc = {};
    desc.size = size;
    desc.usage = usage | WGPUBufferUsage_CopyDst;
    return wgpuDeviceCreateBuffer(w.Device, &desc);
}

void GuiWgpuInit(WGPUDevice device, WGPUTextureFormat target)
{
    w.Device = device;
    w.Queue = wgpuDeviceGetQueue(device);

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
    layouts[1] = w.PictureLayout = wgpuDeviceCreateBindGroupLayout(device, &desc);
    WGPUPipelineLayoutDescriptor layout_desc = {};
    layout_desc.bindGroupLayoutCount = 2;
    layout_desc.bindGroupLayouts = layouts;
    WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(device, &layout_desc);

    const bool subpixel = dual_source;
    ImVector<char> code;
    ImGui::AppendF(&code, "%s%s%s", subpixel ? "enable dual_source_blending;\n" : "", shader, subpixel ? shader_subpixel : shader_plain);
    code.push_back(0);
    w.Pipeline = fan_wgpu_gui_pipeline(device, layout, code.Data, (int)target, subpixel);
    wgpuPipelineLayoutRelease(layout);

    WGPUSamplerDescriptor sampler_desc = {};
    sampler_desc.minFilter = sampler_desc.magFilter = WGPUFilterMode_Linear;
    sampler_desc.mipmapFilter = WGPUMipmapFilterMode_Linear;
    sampler_desc.addressModeU = sampler_desc.addressModeV = sampler_desc.addressModeW = WGPUAddressMode_ClampToEdge;
    sampler_desc.lodMaxClamp = 32.0f;
    sampler_desc.maxAnisotropy = 1;
    WGPUSampler sampler = wgpuDeviceCreateSampler(device, &sampler_desc);
    w.Screen = make_buffer(16, WGPUBufferUsage_Uniform);
    WGPUBindGroupEntry entries[2] = {};
    entries[0].buffer = w.Screen;
    entries[0].size = 16;
    entries[1].binding = 1;
    entries[1].sampler = sampler;
    WGPUBindGroupDescriptor group = {};
    group.layout = layouts[0];
    group.entryCount = 2;
    group.entries = entries;
    w.Common = wgpuDeviceCreateBindGroup(device, &group);
    wgpuSamplerRelease(sampler);
    wgpuBindGroupLayoutRelease(layouts[0]);

    make_atlas(1, 1);
    ImGui::GetIO().Fonts->SetTexID(letters_id);
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
}

void GuiWgpuShutdown()
{
    for (auto& p : w.Pictures.Data)
        wgpuBindGroupRelease((WGPUBindGroup)p.P);
    wgpuBindGroupRelease(w.Letters);
    wgpuTextureViewRelease(w.AtlasView);
    wgpuTextureRelease(w.Atlas);
    wgpuBindGroupRelease(w.Common);
    wgpuBufferRelease(w.Screen);
    if (w.Shapes)
        wgpuBufferRelease(w.Shapes);
    wgpuRenderPipelineRelease(w.Pipeline);
    wgpuBindGroupLayoutRelease(w.PictureLayout);
    wgpuQueueRelease(w.Queue);
    w.~WgpuState();
    new (ImNewWrapper(), &w) WgpuState();
}

void GuiWgpuRender(ImDrawData* data, WGPURenderPassEncoder pass)
{
    const ImVec2 scale = data->FramebufferScale, off = data->DisplayPos;
    const float width = data->DisplaySize.x * scale.x, height = data->DisplaySize.y * scale.y;
    if (width < 1.0f || height < 1.0f || data->TotalShapes == 0)
        return;
    update_atlas();
    if (w.ShapesMost < data->TotalShapes)
    {
        if (w.Shapes)
            wgpuBufferRelease(w.Shapes);        // the browser keeps it until the frames before are done
        w.ShapesMost = data->TotalShapes + data->TotalShapes / 2 + 1024;
        w.Shapes = make_buffer(w.ShapesMost * (int)sizeof(ImDrawShape), WGPUBufferUsage_Vertex);
    }
    w.All.resize(0);
    w.All.reserve(data->TotalShapes);
    for (ImDrawList* list : data->CmdLists)
    {
        const int at = w.All.Size;
        w.All.resize(at + list->Shapes.Size);
        if (list->Shapes.Size)
            memcpy((void*)(w.All.Data + at), list->Shapes.Data, (size_t)list->Shapes.size_in_bytes());
    }
    wgpuQueueWriteBuffer(w.Queue, w.Shapes, 0, w.All.Data, (size_t)w.All.Size * sizeof(ImDrawShape));
    const float screen[4] = { 2.0f / data->DisplaySize.x, -2.0f / data->DisplaySize.y, -1.0f - off.x * 2.0f / data->DisplaySize.x, 1.0f + off.y * 2.0f / data->DisplaySize.y };
    wgpuQueueWriteBuffer(w.Queue, w.Screen, 0, screen, sizeof(screen));

    WGPUBindGroup bound = NULL;
    auto begin = [&] {
        wgpuRenderPassEncoderSetViewport(pass, 0, 0, width, height, 0, 1);
        wgpuRenderPassEncoderSetPipeline(pass, w.Pipeline);
        wgpuRenderPassEncoderSetVertexBuffer(pass, 0, w.Shapes, 0, (uint64_t)w.All.Size * sizeof(ImDrawShape));
        wgpuRenderPassEncoderSetBindGroup(pass, 0, w.Common, 0, NULL);
        bound = NULL;
    };
    begin();
    int first = 0;
    for (ImDrawList* list : data->CmdLists)
    {
        for (const ImDrawCmd& cmd : list->CmdBuffer)
        {
            if (cmd.UserCallback)
            {
                if (cmd.UserCallback != ImDrawCallback_ResetRenderState)
                    cmd.UserCallback(list, &cmd);
                begin();
                continue;
            }
            // edges are rounded, not sizes: on a zoomed page a clip ended a row before the next began, a line through the window
            const uint32_t x0 = (uint32_t)(ImClamp((cmd.ClipRect.x - off.x) * scale.x, 0.0f, width) + 0.5f), y0 = (uint32_t)(ImClamp((cmd.ClipRect.y - off.y) * scale.y, 0.0f, height) + 0.5f);
            const uint32_t x1 = (uint32_t)ImMin(ImClamp((cmd.ClipRect.z - off.x) * scale.x, 0.0f, width) + 0.5f, ImFloor(width)), y1 = (uint32_t)ImMin(ImClamp((cmd.ClipRect.w - off.y) * scale.y, 0.0f, height) + 0.5f, ImFloor(height));
            if (x1 <= x0 || y1 <= y0)
                continue;
            WGPUBindGroup picture = w.Letters;
            const ImTextureID id = cmd.GetTexID();
            if (id != letters_id && id != 0)
            {
                void** known = w.Pictures.GetVoidPtrRef(ImHashData(&id, sizeof(id)), NULL);
                if (!*known)
                    *known = bind_picture((WGPUTextureView)id);
                picture = (WGPUBindGroup)*known;
            }
            if (picture != bound)
                wgpuRenderPassEncoderSetBindGroup(pass, 1, picture, 0, NULL);
            bound = picture;
            wgpuRenderPassEncoderSetScissorRect(pass, x0, y0, x1 - x0, y1 - y0);
            wgpuRenderPassEncoderDraw(pass, 4, cmd.ElemCount, 0, first + cmd.FirstShape);
        }
        first += list->Shapes.Size;
    }
}
#endif

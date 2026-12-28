module;

// Vulkan on the browser's WebGPU, as much of it as fan uses: the engine draws on a page with the code of the desktop.
// Commands are only noted down while they are recorded. They run when they are submitted, on the page's thread, which
// has WebGPU, and what WebGPU needs for them is made then. Whoever submits waits for that, so there are never frames in
// flight and nothing to synchronise: fences are always done, barriers do nothing.
// - memory: what the program can write to is ordinary memory. What it says it wrote (vkFlushMappedMemoryRanges) is sent
//   when it is used. Coherent memory needs no telling: there it is looked for, once a submit
// - shaders: WGSL made by web/shaders.py, found by the checksum of the SPIR-V
// - textures[n] in a shader: the page binds the one meant, a draw whose instances differ in it is split
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fan/utils/utility.h>
#include <emscripten.h>
#include <emscripten/html5.h>
#include <emscripten/html5_webgpu.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <webgpu/webgpu.h>
#include <vulkan/vulkan.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// Runs f(p) on the page's thread and goes on when it throws, noted for the debug panel (fan_web_js_page_debug): the
// thread that waited for it never got its answer and the page stood still for good. Caught here and not in C++, where
// catch (...) lets an error of the browser's through
EM_JS_DEPS(fan_web_try, "$getWasmTableEntry,$UTF8ToString");
EM_JS(int, fan_web_js_try, (const char* what, void* f, void* p), {
  try {
    getWasmTableEntry(f)(p);
    return 1;
  } catch (e) {
    if (e == 'unwind') throw e;
    Module['fanThrew'] = (Module['fanThrew'] || 0) + 1;
    Module['fanThrewLast'] = UTF8ToString(what) + ': ' + String(e).slice(0, 200);
    if (Module['fanThrew'] <= 5) console.error('went on after an error in ' + Module['fanThrewLast'], e);
    return 0;
  }
});
EM_JS(int, fan_web_js_hidden, (), { return document.hidden ? 1 : 0; });
// The canvas drawn through sRGB, as the desktop's window: colours are linear and are blended as light. A canvas has no
// such format of its own, only a view of it, and emscripten's swap chain can't ask for one
EM_JS(void, fan_web_js_canvas_srgb, (WGPUSwapChain chain, WGPUDevice device), {
  const format = navigator.gpu.getPreferredCanvasFormat();
  WebGPU.mgrSwapChain.get(chain).configure({ device: WebGPU.mgrDevice.get(device), format, viewFormats: [format + '-srgb'], alphaMode: 'opaque',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
});
EM_JS(WGPUTextureView, fan_web_js_canvas_view, (WGPUSwapChain chain), {
  Module['fanFrames'] = (Module['fanFrames'] || 0) + 1; // web/shell.html looks whether they go on
  const texture = WebGPU.mgrSwapChain.get(chain).getCurrentTexture();
  return WebGPU.mgrTextureView.create(texture.createView({ format: texture.format + '-srgb' }));
});
// the finished picture of the page looked over for flashes, once a stream is watched (fan_web_js_watch_open)
EM_JS(void, fan_web_js_canvas_watch, (WGPUSwapChain chain, WGPUDevice device), {
  Module.fanWatch?.(Module.fanPageWatched ??= {}, WebGPU.mgrDevice.get(device), WebGPU.mgrSwapChain.get(chain).getCurrentTexture());
});
// letters blended by each colour's own coverage. emscripten's header is from before browsers had it
EM_JS(int, fan_web_js_dual_source, (WGPUDevice device), {
  ['src1', 'one-minus-src1', 'src1-alpha', 'one-minus-src1-alpha'].forEach((name, i) => WebGPU.BlendFactor[0x100 + i] = name);
  return WebGPU.mgrDevice.get(device).features.has('dual-source-blending') ? 1 : 0;
});
EM_JS(int, fan_web_js_canvas_bgra, (), { return navigator.gpu.getPreferredCanvasFormat() == 'bgra8unorm' ? 1 : 0; });

extern "C" void fan_web_poll_motion(void (*told)(void* user, int key, bool mouse_button, bool down), void* user);

module fan.web.page;

import fan.window;

namespace fan::graphics {
  bool page_try(const char* what, void (*f)(void*), void* p) { return fan_web_js_try(what, (void*)f, p); }
  void on_page(std::function<void()> f, bool wait) {
    if (emscripten_is_main_runtime_thread()) {
      f();
      return;
    }
    auto* call = new std::function<void()>(std::move(f));
    auto run = [](void* p) {
      std::unique_ptr<std::function<void()>> call((std::function<void()>*)p);
      page_try("the page's work", [](void* c) { (*(std::function<void()>*)c)(); }, call.get());
    };
    if (wait) { emscripten_proxy_sync(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), run, call); }
    else { emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), run, call); }
  }
}
using fan::graphics::on_page;

namespace {
  constexpr std::uint32_t push_binding = 60, sampler_shift = 100, texture_binding = 40; // as in web/shaders.py
  constexpr std::uint32_t push_size = 256, push_chunk = 1 << 20;

  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  std::atomic<std::uint64_t> last_id{0};
  std::mutex submit_mutex;

  // each thing once, a missing feature would fill the console otherwise
  void say_once(const std::string& text) {
    static std::mutex mutex;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> guard(mutex);
    if (said.insert(text).second) { std::fputs(("web vulkan: " + text + "\n").c_str(), stderr); }
  }

  WGPUTextureFormat to_web(VkFormat f) {
    switch (f) {
      case VK_FORMAT_R8_UNORM: return WGPUTextureFormat_R8Unorm;
      case VK_FORMAT_R8_UINT: return WGPUTextureFormat_R8Uint;
      case VK_FORMAT_R8G8_UNORM: return WGPUTextureFormat_RG8Unorm;
      case VK_FORMAT_R8G8B8A8_UNORM: return WGPUTextureFormat_RGBA8Unorm;
      case VK_FORMAT_R8G8B8A8_SRGB: return WGPUTextureFormat_RGBA8UnormSrgb;
      case VK_FORMAT_B8G8R8A8_UNORM: return WGPUTextureFormat_BGRA8Unorm;
      case VK_FORMAT_B8G8R8A8_SRGB: return WGPUTextureFormat_BGRA8UnormSrgb;
      case VK_FORMAT_R16_SFLOAT: return WGPUTextureFormat_R16Float;
      case VK_FORMAT_R16G16_SFLOAT: return WGPUTextureFormat_RG16Float;
      case VK_FORMAT_R16G16B16A16_SFLOAT: return WGPUTextureFormat_RGBA16Float;
      case VK_FORMAT_R32_SFLOAT: return WGPUTextureFormat_R32Float;
      case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return WGPUTextureFormat_RG11B10Ufloat;
      case VK_FORMAT_D32_SFLOAT: return WGPUTextureFormat_Depth32Float;
      default: return WGPUTextureFormat_Undefined;
    }
  }
  std::uint32_t bytes_of(VkFormat f) {
    switch (f) {
      case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_UINT: return 1;
      case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R16_SFLOAT: return 2;
      case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
      default: return 4;
    }
  }
  bool is_depth(VkFormat f) { return f == VK_FORMAT_D32_SFLOAT; }
  bool can_store(VkFormat f) {
    return f == VK_FORMAT_R16G16B16A16_SFLOAT || f == VK_FORMAT_R16G16_SFLOAT || f == VK_FORMAT_R32_SFLOAT || f == VK_FORMAT_R8G8B8A8_UNORM;
  }
  WGPUCompareFunction to_web(VkCompareOp op) { return (WGPUCompareFunction)(WGPUCompareFunction_Never + (int)op); }

  WGPUBlendFactor to_web(VkBlendFactor f) {
    switch (f) {
      case VK_BLEND_FACTOR_ZERO: return WGPUBlendFactor_Zero;
      case VK_BLEND_FACTOR_ONE: return WGPUBlendFactor_One;
      case VK_BLEND_FACTOR_SRC_COLOR: return WGPUBlendFactor_Src;
      case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return WGPUBlendFactor_OneMinusSrc;
      case VK_BLEND_FACTOR_DST_COLOR: return WGPUBlendFactor_Dst;
      case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return WGPUBlendFactor_OneMinusDst;
      case VK_BLEND_FACTOR_SRC_ALPHA: return WGPUBlendFactor_SrcAlpha;
      case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return WGPUBlendFactor_OneMinusSrcAlpha;
      case VK_BLEND_FACTOR_DST_ALPHA: return WGPUBlendFactor_DstAlpha;
      case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return WGPUBlendFactor_OneMinusDstAlpha;
      case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return WGPUBlendFactor_SrcAlphaSaturated;
      case VK_BLEND_FACTOR_SRC1_COLOR: return (WGPUBlendFactor)0x100; // fan_web_js_dual_source
      case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return (WGPUBlendFactor)0x101;
      case VK_BLEND_FACTOR_SRC1_ALPHA: return (WGPUBlendFactor)0x102;
      case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return (WGPUBlendFactor)0x103;
      default: return WGPUBlendFactor_One;
    }
  }
  WGPUBlendOperation to_web(VkBlendOp op) {
    switch (op) {
      case VK_BLEND_OP_SUBTRACT: return WGPUBlendOperation_Subtract;
      case VK_BLEND_OP_REVERSE_SUBTRACT: return WGPUBlendOperation_ReverseSubtract;
      case VK_BLEND_OP_MIN: return WGPUBlendOperation_Min;
      case VK_BLEND_OP_MAX: return WGPUBlendOperation_Max;
      default: return WGPUBlendOperation_Add;
    }
  }
}

//------------------------------------------------------- Vulkan's objects

namespace {
  struct run_t;
  using command_t = std::function<void(run_t&)>;
}

extern "C++" { // declared by vulkan.h, not by this module
struct VkDeviceMemory_T { std::uint8_t* data = nullptr; VkDeviceSize size = 0; bool coherent = false; std::vector<VkBuffer> buffers; };
struct VkBuffer_T {
  VkDeviceSize size = 0;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize at = 0;
  WGPUBuffer web = nullptr;
  std::uint64_t id = 0;
  std::vector<std::uint8_t> sent; // what the graphics card has, for memory the program writes to
  std::vector<std::pair<VkDeviceSize, VkDeviceSize>> wrote; // from, to: not sent yet
  std::uint64_t looked_at = 0; // the submit that last looked for changes, the program waits meanwhile
  std::uint8_t* host() const { return memory && memory->data ? memory->data + at : nullptr; }
};
struct VkImage_T {
  VkImageCreateInfo info{};
  WGPUTexture web = nullptr;
  bool canvas = false;
};
struct VkImageView_T {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format{};
  VkImageSubresourceRange range{};
  WGPUTextureView web = nullptr;
  std::uint64_t id = 0;
};
struct VkSampler_T { VkSamplerCreateInfo info{}; WGPUSampler web = nullptr; std::uint64_t id = 0; };
struct VkDescriptorSetLayout_T { std::vector<std::pair<std::uint32_t, std::uint32_t>> bindings; }; // binding, how many
struct VkDescriptorSet_T {
  struct slot_t {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, range = VK_WHOLE_SIZE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
  };
  std::map<std::uint32_t, std::vector<slot_t>> slots;
};
struct VkPipelineLayout_T {};
struct VkSwapchainKHR_T { VkImage_T image; WGPUSwapChain web = nullptr; fan::vec2i size = 0; };
struct VkSurfaceKHR_T { GLFWwindow* window = nullptr; };

struct VkShaderEXT_T {
  enum kind_e { uniform, storage_read, storage_write, texture, sampler, image };
  struct binding_t {
    std::uint32_t at;
    kind_e kind;
    WGPUTextureFormat format = WGPUTextureFormat_Undefined;
    WGPUStorageTextureAccess access = WGPUStorageTextureAccess_WriteOnly;
  };
  struct texture_t { bool from_instance; std::uint32_t at, stride; };
  std::string code;
  std::vector<binding_t> bindings;
  std::vector<texture_t> textures;
  std::uint32_t outputs = 0; // colours a fragment shader writes, a bit each
  WGPUShaderModule web = nullptr;
  std::uint64_t id = 0;
};
struct VkShaderModule_T : VkShaderEXT_T {};

namespace {
  struct vertex_input_t {
    std::vector<VkVertexInputBindingDescription> buffers;
    std::vector<VkVertexInputAttributeDescription> parts;
  };
  struct state_t { // what decides about a WebGPU pipeline
    VkShaderEXT vertex = VK_NULL_HANDLE, fragment = VK_NULL_HANDLE;
    vertex_input_t input;
    std::array<VkBool32, 8> blend{};
    std::array<VkColorBlendEquationEXT, 8> equation{};
    std::array<VkColorComponentFlags, 8> mask{15, 15, 15, 15, 15, 15, 15, 15};
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    VkFrontFace front = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    VkBool32 depth_test = VK_FALSE, depth_write = VK_FALSE;
    VkCompareOp depth_compare = VK_COMPARE_OP_ALWAYS;
  };
  struct attachment_t { VkImageView view = VK_NULL_HANDLE; VkAttachmentLoadOp load{}; VkAttachmentStoreOp store{}; VkClearValue clear{}; };
  struct pipeline_t { WGPURenderPipeline draw = nullptr; WGPUComputePipeline compute = nullptr; WGPUBindGroupLayout layout = nullptr; };
}
struct VkPipeline_T { state_t state; };
struct VkRenderPass_T { std::vector<VkAttachmentDescription> attachments; };
struct VkFramebuffer_T { std::vector<VkImageView> views; };

struct VkCommandBuffer_T { void* loader = nullptr; std::vector<command_t> commands; bool shows = false; };
struct VkCommandPool_T { std::vector<VkCommandBuffer> buffers; };
struct VkFence_T {};
struct VkSemaphore_T {};
struct VkQueryPool_T {};
struct VkPipelineCache_T {};
struct VkDescriptorPool_T { std::vector<VkDescriptorSet> sets; };
}

namespace {
  // what was destroyed goes on the page's thread, and with it the bindings that name it
  std::mutex gone_mutex;
  std::vector<std::function<void()>> gone;
  void later(std::function<void()> f) {
    std::lock_guard<std::mutex> guard(gone_mutex);
    gone.push_back(std::move(f));
  }

  std::map<std::string, pipeline_t> pipelines;
  std::map<std::string, WGPUBindGroup> groups;
  std::vector<WGPUBuffer> push_buffers;
  std::uint64_t submits = 0;
  std::mutex wrote_mutex;

  struct key_t {
    std::string bytes;
    template <typename T> void add(const T& v) { bytes.append((const char*)&v, sizeof(v)); }
  };

  //------------------------------------------------------- on the page's thread

  void wrote(VkBuffer b, VkDeviceSize at, VkDeviceSize size) {
    b->looked_at = 0;
    std::lock_guard<std::mutex> guard(wrote_mutex);
    if (!b->wrote.empty() && at <= b->wrote.back().second && at >= b->wrote.back().first) { b->wrote.back().second = std::max(b->wrote.back().second, at + size); }
    else { b->wrote.push_back({at, at + size}); }
  }
  void send(VkBuffer b) { // to the graphics card, what changed of it
    const bool made = !b->web;
    if (made) {
      WGPUBufferDescriptor d = {};
      d.size = (b->size + 3) & ~3ull;
      d.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc | WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform | WGPUBufferUsage_Vertex;
      b->web = wgpuDeviceCreateBuffer(device, &d);
      b->id = ++last_id;
      b->sent.clear();
    }
    auto* now = b->host();
    if (now && !b->memory->coherent) {
      std::vector<std::pair<VkDeviceSize, VkDeviceSize>> wrote;
      {
        std::lock_guard<std::mutex> guard(wrote_mutex);
        wrote.swap(b->wrote);
      }
      if (made) { wrote = {{0, b->size}}; }
      std::ranges::sort(wrote);
      for (std::size_t i = 0; i < wrote.size();) { // close ones together
        auto [from, to] = wrote[i];
        for (++i; i < wrote.size() && wrote[i].first <= to + 1024; ++i) { to = std::max(to, wrote[i].second); }
        from &= ~3ull;
        to = (to + 3) & ~3ull; // there is room: memory is given in 256
        wgpuQueueWriteBuffer(queue, b->web, from, now + from, to - from);
      }
      return;
    }
    if (!now || b->looked_at == submits) { return; }
    b->looked_at = submits;
    if (b->sent.size() != b->size) {
      b->sent.assign(now, now + b->size);
      b->sent.resize((b->size + 3) & ~3ull);
      wgpuQueueWriteBuffer(queue, b->web, 0, b->sent.data(), b->sent.size());
      b->sent.resize(b->size);
      return;
    }
    constexpr std::size_t step = 1024;
    for (std::size_t from = 0; from < b->size;) { // the parts that differ, close ones together
      if (std::memcmp(now + from, b->sent.data() + from, std::min<std::size_t>(step, b->size - from)) == 0) { from += step; continue; }
      std::size_t to = from + step;
      while (to < b->size && std::memcmp(now + to, b->sent.data() + to, std::min<std::size_t>(step, b->size - to)) != 0) { to += step; }
      const std::size_t end = std::min<std::size_t>(to, b->size);
      std::memcpy(b->sent.data() + from, now + from, end - from);
      if ((end - from) % 4 == 0) { wgpuQueueWriteBuffer(queue, b->web, from, b->sent.data() + from, end - from); }
      else {
        std::vector<std::uint8_t> padded(b->sent.data() + from, b->sent.data() + end);
        padded.resize((padded.size() + 3) & ~3ull);
        wgpuQueueWriteBuffer(queue, b->web, from, padded.data(), padded.size());
      }
      from = to;
    }
  }

  WGPUTexture texture_of(VkImage i) {
    if (i->web || i->canvas) { return i->web; }
    const auto format = to_web(i->info.format);
    if (format == WGPUTextureFormat_Undefined) {
      say_once("no format " + std::to_string((int)i->info.format));
      return nullptr;
    }
    WGPUTextureDescriptor d = {};
    d.dimension = WGPUTextureDimension_2D;
    d.size = {i->info.extent.width, i->info.extent.height, std::max(1u, i->info.arrayLayers)};
    d.format = format;
    d.mipLevelCount = std::max(1u, i->info.mipLevels);
    d.sampleCount = 1;
    d.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
    if (i->info.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) { d.usage |= WGPUTextureUsage_RenderAttachment; }
    if ((i->info.usage & VK_IMAGE_USAGE_STORAGE_BIT) && can_store(i->info.format)) { d.usage |= WGPUTextureUsage_StorageBinding; }
    return i->web = wgpuDeviceCreateTexture(device, &d);
  }
  WGPUTextureView view_of(VkImageView v) {
    if (!v || v->web || v->image->canvas) { return v ? v->web : nullptr; }
    auto texture = texture_of(v->image);
    if (!texture) { return nullptr; }
    WGPUTextureViewDescriptor d = {};
    d.format = to_web(v->image->info.format);
    d.dimension = WGPUTextureViewDimension_2D;
    d.baseMipLevel = v->range.baseMipLevel;
    d.mipLevelCount = v->range.levelCount == VK_REMAINING_MIP_LEVELS ? std::max(1u, v->image->info.mipLevels) - v->range.baseMipLevel : v->range.levelCount;
    d.baseArrayLayer = v->range.baseArrayLayer;
    d.arrayLayerCount = 1;
    d.aspect = WGPUTextureAspect_All;
    v->id = ++last_id;
    return v->web = wgpuTextureCreateView(texture, &d);
  }
  WGPUSampler sampler_of(VkSampler s) {
    if (s->web) { return s->web; }
    auto mode = [](VkSamplerAddressMode m) {
      return m == VK_SAMPLER_ADDRESS_MODE_REPEAT ? WGPUAddressMode_Repeat :
        m == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT ? WGPUAddressMode_MirrorRepeat : WGPUAddressMode_ClampToEdge;
    };
    WGPUSamplerDescriptor d = {};
    d.addressModeU = mode(s->info.addressModeU);
    d.addressModeV = mode(s->info.addressModeV);
    d.addressModeW = mode(s->info.addressModeW);
    d.magFilter = s->info.magFilter == VK_FILTER_LINEAR ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
    d.minFilter = s->info.minFilter == VK_FILTER_LINEAR ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
    d.mipmapFilter = s->info.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
    d.lodMinClamp = std::max(0.f, s->info.minLod);
    d.lodMaxClamp = std::clamp(s->info.maxLod, d.lodMinClamp, 32.f);
    d.maxAnisotropy = 1;
    s->id = ++last_id;
    return s->web = wgpuDeviceCreateSampler(device, &d);
  }
  WGPUShaderModule module_of(VkShaderEXT s) {
    if (s->web) { return s->web; }
    WGPUShaderModuleWGSLDescriptor code = {};
    code.chain.sType = WGPUSType_ShaderModuleWGSLDescriptor;
    code.code = s->code.c_str();
    WGPUShaderModuleDescriptor d = {};
    d.nextInChain = &code.chain;
    return s->web = wgpuDeviceCreateShaderModule(device, &d);
  }

  WGPUBindGroupLayout make_layout(std::initializer_list<std::pair<VkShaderEXT, WGPUShaderStageFlags>> shaders) {
    std::map<std::uint32_t, WGPUBindGroupLayoutEntry> entries;
    for (auto [shader, stage] : shaders) {
      if (!shader) { continue; }
      for (const auto& b : shader->bindings) {
        auto& e = entries[b.at];
        e.binding = b.at;
        e.visibility |= stage;
        using s_t = VkShaderEXT_T;
        switch (b.kind) {
          case s_t::uniform: e.buffer.type = WGPUBufferBindingType_Uniform; e.buffer.hasDynamicOffset = b.at == push_binding; break;
          case s_t::storage_read: e.buffer.type = WGPUBufferBindingType_ReadOnlyStorage; break;
          case s_t::storage_write: e.buffer.type = WGPUBufferBindingType_Storage; break;
          case s_t::texture: e.texture.sampleType = WGPUTextureSampleType_Float; e.texture.viewDimension = WGPUTextureViewDimension_2D; break;
          case s_t::sampler: e.sampler.type = WGPUSamplerBindingType_Filtering; break;
          case s_t::image:
            e.storageTexture.access = b.access;
            e.storageTexture.format = b.format;
            e.storageTexture.viewDimension = WGPUTextureViewDimension_2D;
            break;
        }
      }
    }
    std::vector<WGPUBindGroupLayoutEntry> list;
    for (auto& [at, e] : entries) { list.push_back(e); }
    WGPUBindGroupLayoutDescriptor d = {};
    d.entryCount = list.size();
    d.entries = list.data();
    return wgpuDeviceCreateBindGroupLayout(device, &d);
  }
  WGPUPipelineLayout pipeline_layout(WGPUBindGroupLayout layout) {
    WGPUPipelineLayoutDescriptor d = {};
    d.bindGroupLayoutCount = 1;
    d.bindGroupLayouts = &layout;
    return wgpuDeviceCreatePipelineLayout(device, &d);
  }

  WGPUVertexFormat vertex_format(VkFormat f) {
    switch (f) {
      case VK_FORMAT_R32_SFLOAT: return WGPUVertexFormat_Float32;
      case VK_FORMAT_R32G32_SFLOAT: return WGPUVertexFormat_Float32x2;
      case VK_FORMAT_R32G32B32_SFLOAT: return WGPUVertexFormat_Float32x3;
      case VK_FORMAT_R32G32B32A32_SFLOAT: return WGPUVertexFormat_Float32x4;
      case VK_FORMAT_R32_UINT: return WGPUVertexFormat_Uint32;
      case VK_FORMAT_R32G32B32A32_UINT: return WGPUVertexFormat_Uint32x4;
      default: say_once("no vertex format " + std::to_string((int)f)); return WGPUVertexFormat_Float32;
    }
  }

  // runs the commands of one submit
  struct run_t {
    WGPUCommandEncoder encoder = nullptr;
    bool used = false; // it has commands
    WGPURenderPassEncoder pass = nullptr;
    std::vector<WGPUTextureFormat> colors;
    WGPUTextureFormat depth = WGPUTextureFormat_Undefined;
    fan::vec2ui pass_size = 0;

    state_t state;
    VkShaderEXT compute = VK_NULL_HANDLE;
    VkDescriptorSet sets[2]{}; // drawing, computing
    std::map<std::uint32_t, VkDescriptorSet_T::slot_t> pushed_slots;
    std::array<std::pair<VkBuffer, VkDeviceSize>, 4> vertex_buffers{};
    VkViewport viewport{};
    VkRect2D scissor{};
    std::array<std::uint8_t, push_size> push{};
    bool push_changed = true;
    std::vector<std::uint8_t> pushes;
    WGPUTextureView canvas = nullptr;
    VkSwapchainKHR chain = VK_NULL_HANDLE;

    WGPUCommandEncoder encode() {
      if (!encoder) { encoder = wgpuDeviceCreateCommandEncoder(device, nullptr); }
      used = true;
      return encoder;
    }
    void end_pass() {
      if (!pass) { return; }
      wgpuRenderPassEncoderEnd(pass);
      wgpuRenderPassEncoderRelease(pass);
      pass = nullptr;
    }
    void flush() {
      end_pass();
      for (std::size_t i = 0; i * push_chunk < pushes.size(); ++i) {
        wgpuQueueWriteBuffer(queue, push_buffers[i], 0, pushes.data() + i * push_chunk, std::min<std::size_t>(push_chunk, pushes.size() - i * push_chunk));
      }
      pushes.clear();
      push_changed = true;
      if (!encoder) { return; }
      WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
      wgpuQueueSubmit(queue, 1, &commands);
      wgpuCommandBufferRelease(commands);
      wgpuCommandEncoderRelease(encoder);
      encoder = nullptr;
      used = false;
    }
    // before something is written to the graphics card at once: what was asked for earlier still sees the old
    void write_now() { if (used) { flush(); } }

    void begin(const std::vector<attachment_t>& color, const attachment_t* depth_at, fan::vec2ui size) {
      end_pass();
      colors.clear();
      depth = WGPUTextureFormat_Undefined;
      pass_size = size;
      std::vector<WGPURenderPassColorAttachment> out;
      for (const auto& a : color) {
        WGPURenderPassColorAttachment c = {};
        c.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
        if (a.view && a.view->image->canvas) {
          if (!canvas) { canvas = fan_web_js_canvas_view(chain->web); }
          c.view = canvas;
        }
        else { c.view = view_of(a.view); }
        colors.push_back(c.view ? to_web(a.view->image->info.format) : WGPUTextureFormat_Undefined);
        c.loadOp = a.load == VK_ATTACHMENT_LOAD_OP_LOAD ? WGPULoadOp_Load : WGPULoadOp_Clear;
        c.storeOp = a.store == VK_ATTACHMENT_STORE_OP_STORE ? WGPUStoreOp_Store : WGPUStoreOp_Discard;
        c.clearValue = {a.clear.color.float32[0], a.clear.color.float32[1], a.clear.color.float32[2], a.clear.color.float32[3]};
        out.push_back(c);
      }
      WGPURenderPassDepthStencilAttachment d = {};
      WGPURenderPassDescriptor info = {};
      if (depth_at && depth_at->view) {
        d.view = view_of(depth_at->view);
        d.depthLoadOp = depth_at->load == VK_ATTACHMENT_LOAD_OP_LOAD ? WGPULoadOp_Load : WGPULoadOp_Clear;
        d.depthStoreOp = depth_at->store == VK_ATTACHMENT_STORE_OP_STORE ? WGPUStoreOp_Store : WGPUStoreOp_Discard;
        d.depthClearValue = depth_at->clear.depthStencil.depth;
        depth = to_web(depth_at->view->image->info.format);
        info.depthStencilAttachment = &d;
      }
      info.colorAttachmentCount = out.size();
      info.colorAttachments = out.data();
      pass = wgpuCommandEncoderBeginRenderPass(encode(), &info);
    }

    const VkDescriptorSet_T::slot_t* slot(int which, std::uint32_t binding, std::uint32_t index = 0) {
      if (auto it = pushed_slots.find(binding); it != pushed_slots.end() && index == 0) { return &it->second; }
      if (!sets[which]) { return nullptr; }
      auto it = sets[which]->slots.find(binding);
      return it == sets[which]->slots.end() || index >= it->second.size() ? nullptr : &it->second[index];
    }

    // the shaders' bindings as they are now. chosen: the number in textures[] for each texture of the fragment shader
    bool bind(const pipeline_t& p, std::initializer_list<VkShaderEXT> shaders, int which, const std::vector<std::uint32_t>& chosen,
      WGPUBindGroup& group, std::vector<std::uint32_t>& offsets) {
      std::map<std::uint32_t, WGPUBindGroupEntry> entries;
      key_t key;
      key.add(p.layout);
      for (auto shader : shaders) {
        if (!shader) { continue; }
        for (const auto& b : shader->bindings) {
          if (entries.contains(b.at)) { continue; }
          WGPUBindGroupEntry e = {};
          e.binding = b.at;
          if (b.at == push_binding) {
            if (push_changed) {
              push_changed = false;
              pushes.insert(pushes.end(), push.begin(), push.end());
            }
            const std::uint32_t at = pushes.size() - push_size, chunk = at / push_chunk;
            while (push_buffers.size() <= chunk) {
              WGPUBufferDescriptor d = {};
              d.size = push_chunk;
              d.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
              push_buffers.push_back(wgpuDeviceCreateBuffer(device, &d));
            }
            offsets = {at % push_chunk};
            e.buffer = push_buffers[chunk];
            e.size = push_size;
            key.add(chunk);
            entries[b.at] = e;
            continue;
          }
          const std::uint32_t n = b.kind == VkShaderEXT_T::sampler ? b.at - sampler_shift : b.at;
          const auto* from = n >= texture_binding ? n - texture_binding < chosen.size() ? slot(which, 2, chosen[n - texture_binding]) : nullptr : slot(which, n);
          if (!from) { return missing(n); }
          switch (b.kind) {
            case VkShaderEXT_T::texture:
            case VkShaderEXT_T::image:
              if (!(e.textureView = view_of(from->view))) { return missing(n); }
              key.add(from->view->id);
              break;
            case VkShaderEXT_T::sampler:
              if (!from->sampler) { return missing(n); }
              e.sampler = sampler_of(from->sampler);
              key.add(from->sampler->id);
              break;
            default:
              if (!from->buffer) { return missing(n); }
              send(from->buffer);
              e.buffer = from->buffer->web;
              e.offset = from->offset;
              e.size = ((from->range == VK_WHOLE_SIZE ? from->buffer->size - from->offset : from->range) + 3) & ~3ull;
              key.add(from->buffer->id);
              key.add(e.offset);
              key.add(e.size);
          }
          entries[b.at] = e;
        }
      }
      auto& known = groups[key.bytes];
      if (!known) {
        std::vector<WGPUBindGroupEntry> list;
        for (auto& [at, e] : entries) { list.push_back(e); }
        WGPUBindGroupDescriptor d = {};
        d.layout = p.layout;
        d.entryCount = list.size();
        d.entries = list.data();
        known = wgpuDeviceCreateBindGroup(device, &d);
      }
      group = known;
      return true;
    }
    static bool missing(std::uint32_t binding) {
      say_once("nothing at binding " + std::to_string(binding) + ", not drawn");
      return false;
    }

    const pipeline_t& draw_pipeline() {
      const auto& s = state;
      key_t key;
      key.add(s.vertex->id);
      key.add(s.fragment ? s.fragment->id : 0);
      for (std::size_t i = 0; i < colors.size(); ++i) {
        key.add(colors[i]);
        key.add(s.blend[i]);
        key.add(s.mask[i]);
        if (s.blend[i]) { key.add(s.equation[i]); }
      }
      key.add(depth);
      key.add(s.topology);
      key.add(s.cull);
      key.add(s.front);
      key.add(s.depth_test);
      key.add(s.depth_write);
      key.add(s.depth_compare);
      for (const auto& b : s.input.buffers) { key.add(b); }
      for (const auto& a : s.input.parts) { key.add(a); }
      auto& p = pipelines[key.bytes];
      if (p.draw) { return p; }

      p.layout = make_layout({{s.vertex, WGPUShaderStage_Vertex}, {s.fragment, WGPUShaderStage_Fragment}});
      WGPURenderPipelineDescriptor d = {};
      d.layout = pipeline_layout(p.layout);
      d.vertex.module = module_of(s.vertex);
      d.vertex.entryPoint = "main";
      std::vector<std::vector<WGPUVertexAttribute>> parts(s.input.buffers.size());
      std::vector<WGPUVertexBufferLayout> buffers;
      for (std::size_t i = 0; i < s.input.buffers.size(); ++i) {
        const auto& b = s.input.buffers[i];
        for (const auto& a : s.input.parts) {
          if (a.binding == b.binding) { parts[i].push_back({vertex_format(a.format), a.offset, a.location}); }
        }
        buffers.push_back({b.stride, b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex,
          parts[i].size(), parts[i].data()});
      }
      d.vertex.bufferCount = buffers.size();
      d.vertex.buffers = buffers.data();
      switch (s.topology) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: d.primitive.topology = WGPUPrimitiveTopology_PointList; break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: d.primitive.topology = WGPUPrimitiveTopology_LineList; break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: d.primitive.topology = WGPUPrimitiveTopology_LineStrip; break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: d.primitive.topology = WGPUPrimitiveTopology_TriangleStrip; break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: say_once("no triangle fans"); [[fallthrough]];
        default: d.primitive.topology = WGPUPrimitiveTopology_TriangleList;
      }
      d.primitive.cullMode = s.cull == VK_CULL_MODE_BACK_BIT ? WGPUCullMode_Back : s.cull == VK_CULL_MODE_FRONT_BIT ? WGPUCullMode_Front : WGPUCullMode_None;
      d.primitive.frontFace = s.front == VK_FRONT_FACE_CLOCKWISE ? WGPUFrontFace_CW : WGPUFrontFace_CCW;
      WGPUDepthStencilState depth_state = {};
      if (depth != WGPUTextureFormat_Undefined) {
        depth_state.format = depth;
        depth_state.depthWriteEnabled = s.depth_test && s.depth_write;
        depth_state.depthCompare = s.depth_test ? to_web(s.depth_compare) : WGPUCompareFunction_Always;
        depth_state.stencilFront.compare = depth_state.stencilBack.compare = WGPUCompareFunction_Always;
        depth_state.stencilFront.failOp = depth_state.stencilFront.depthFailOp = depth_state.stencilFront.passOp = WGPUStencilOperation_Keep;
        depth_state.stencilBack.failOp = depth_state.stencilBack.depthFailOp = depth_state.stencilBack.passOp = WGPUStencilOperation_Keep;
        d.depthStencil = &depth_state;
      }
      d.multisample.count = 1;
      d.multisample.mask = 0xffffffff;
      std::array<WGPUBlendState, 8> blends{};
      std::vector<WGPUColorTargetState> targets;
      for (std::size_t i = 0; i < colors.size(); ++i) {
        WGPUColorTargetState t = {};
        t.format = colors[i];
        t.writeMask = s.fragment && (s.fragment->outputs & (1u << i)) ? s.mask[i] : 0;
        if (s.blend[i]) {
          const auto& e = s.equation[i];
          auto part = [](VkBlendOp op, VkBlendFactor src, VkBlendFactor dst) {
            // smallest and largest take no factors
            const bool plain = op == VK_BLEND_OP_MIN || op == VK_BLEND_OP_MAX;
            return WGPUBlendComponent{to_web(op), plain ? WGPUBlendFactor_One : to_web(src), plain ? WGPUBlendFactor_One : to_web(dst)};
          };
          blends[i] = {part(e.colorBlendOp, e.srcColorBlendFactor, e.dstColorBlendFactor), part(e.alphaBlendOp, e.srcAlphaBlendFactor, e.dstAlphaBlendFactor)};
          t.blend = &blends[i];
        }
        targets.push_back(t);
      }
      WGPUFragmentState fragment = {};
      if (s.fragment) {
        fragment.module = module_of(s.fragment);
        fragment.entryPoint = "main";
        fragment.targetCount = targets.size();
        fragment.targets = targets.data();
        d.fragment = &fragment;
      }
      p.draw = wgpuDeviceCreateRenderPipeline(device, &d);
      wgpuPipelineLayoutRelease(d.layout);
      return p;
    }

    void draw(std::uint32_t vertices, std::uint32_t instances, std::uint32_t first_vertex, std::uint32_t first_instance) {
      if (!pass || !state.vertex || !vertices || !instances) { return; }
      if (state.vertex->code.empty() || (state.fragment && state.fragment->code.empty())) { return; }
      const auto x1 = std::clamp<std::int64_t>(scissor.offset.x, 0, pass_size.x), y1 = std::clamp<std::int64_t>(scissor.offset.y, 0, pass_size.y);
      const auto x2 = std::clamp<std::int64_t>((std::int64_t)scissor.offset.x + scissor.extent.width, x1, pass_size.x);
      const auto y2 = std::clamp<std::int64_t>((std::int64_t)scissor.offset.y + scissor.extent.height, y1, pass_size.y);
      if (x2 <= x1 || y2 <= y1 || viewport.width == 0 || viewport.height == 0) { return; }
      const auto& p = draw_pipeline();
      wgpuRenderPassEncoderSetPipeline(pass, p.draw);
      wgpuRenderPassEncoderSetViewport(pass, viewport.x, viewport.y, viewport.width, viewport.height, viewport.minDepth, viewport.maxDepth);
      wgpuRenderPassEncoderSetScissorRect(pass, x1, y1, x2 - x1, y2 - y1);
      for (const auto& b : state.input.buffers) {
        auto [buffer, at] = vertex_buffers[b.binding];
        if (!buffer) { return; }
        send(buffer);
        wgpuRenderPassEncoderSetVertexBuffer(pass, b.binding, buffer->web, at, wgpuBufferGetSize(buffer->web) - at);
      }

      static const std::vector<VkShaderEXT_T::texture_t> none;
      const auto& textures = state.fragment ? state.fragment->textures : none;
      std::vector<std::uint32_t> chosen(textures.size());
      auto choose = [&](std::uint32_t instance, std::vector<std::uint32_t>& out) {
        for (std::size_t i = 0; i < textures.size(); ++i) {
          const auto& t = textures[i];
          if (!t.from_instance) { std::memcpy(&out[i], &push[t.at], 4); continue; }
          const auto* s = slot(0, 0);
          const auto* host = s && s->buffer ? s->buffer->host() : nullptr;
          const std::uint64_t at = (s ? s->offset : 0) + (std::uint64_t)instance * t.stride + t.at;
          out[i] = 0;
          if (host && at + 4 <= s->buffer->size) { std::memcpy(&out[i], host + at, 4); }
        }
      };
      const bool splits = std::ranges::any_of(textures, [](const auto& t) { return t.from_instance; });
      const std::uint32_t end = first_instance + instances;
      for (std::uint32_t from = first_instance; from < end;) {
        choose(from, chosen);
        std::uint32_t to = splits ? from + 1 : end;
        for (std::vector<std::uint32_t> next = chosen; to < end; ++to) {
          choose(to, next);
          if (next != chosen) { break; }
        }
        WGPUBindGroup group = nullptr;
        std::vector<std::uint32_t> offsets;
        if (bind(p, {state.vertex, state.fragment}, 0, chosen, group, offsets)) {
          wgpuRenderPassEncoderSetBindGroup(pass, 0, group, offsets.size(), offsets.data());
          wgpuRenderPassEncoderDraw(pass, vertices, to - from, first_vertex, from);
        }
        from = to;
      }
    }

    void dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
      if (!compute || compute->code.empty()) { return; }
      key_t key;
      key.add(compute->id);
      auto& p = pipelines[key.bytes];
      if (!p.compute) {
        p.layout = make_layout({{compute, WGPUShaderStage_Compute}});
        WGPUComputePipelineDescriptor d = {};
        d.layout = pipeline_layout(p.layout);
        d.compute.module = module_of(compute);
        d.compute.entryPoint = "main";
        p.compute = wgpuDeviceCreateComputePipeline(device, &d);
        wgpuPipelineLayoutRelease(d.layout);
      }
      WGPUBindGroup group = nullptr;
      std::vector<std::uint32_t> offsets;
      if (!bind(p, {compute}, 1, {}, group, offsets)) { return; }
      end_pass();
      WGPUComputePassEncoder c = wgpuCommandEncoderBeginComputePass(encode(), nullptr);
      wgpuComputePassEncoderSetPipeline(c, p.compute);
      wgpuComputePassEncoderSetBindGroup(c, 0, group, offsets.size(), offsets.data());
      wgpuComputePassEncoderDispatchWorkgroups(c, x, y, z);
      wgpuComputePassEncoderEnd(c);
      wgpuComputePassEncoderRelease(c);
    }
  };

  void run_commands(std::vector<command_t>& commands, VkSwapchainKHR chain = VK_NULL_HANDLE) {
    ++submits;
    std::vector<std::function<void()>> old;
    {
      std::lock_guard<std::mutex> guard(gone_mutex);
      old.swap(gone);
    }
    if (!old.empty() || groups.size() > 4000) {
      for (auto& [k, g] : groups) { wgpuBindGroupRelease(g); }
      groups.clear();
    }
    run_t run;
    run.chain = chain;
    for (auto& c : commands) { c(run); }
    run.flush();
    if (run.canvas) { wgpuTextureViewRelease(run.canvas); }
    for (auto& f : old) { f(); }
  }

  void add(VkCommandBuffer c, command_t f) { c->commands.push_back(std::move(f)); }

  //------------------------------------------------------- shaders

  std::uint32_t crc32(const void* data, std::size_t size) {
    static const auto table = [] {
      std::array<std::uint32_t, 256> t{};
      for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) { c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1; }
        t[i] = c;
      }
      return t;
    }();
    std::uint32_t c = 0xffffffff;
    for (std::size_t i = 0; i < size; ++i) { c = table[(c ^ ((const std::uint8_t*)data)[i]) & 255] ^ (c >> 8); }
    return c ^ 0xffffffff;
  }

  void load_shader(VkShaderEXT s, const void* spirv, std::size_t size) {
    s->id = ++last_id;
    char path[64];
    std::snprintf(path, sizeof(path), "/shaders/wgsl/%08x.wgsl", (unsigned)crc32(spirv, size));
    std::ifstream file(path, std::ios::binary);
    if (!file) {
      say_once(std::string("no shader ") + path + ", what it draws is left out");
      return;
    }
    s->code.assign(std::istreambuf_iterator<char>(file), {});
    // the first line: where the number of each texture is, see split_textures in web/shaders.py
    std::istringstream first(s->code.substr(2, s->code.find('\n') - 2));
    for (std::string t; first >> t;) {
      VkShaderEXT_T::texture_t texture{t[0] == 'i', (std::uint32_t)std::atoi(t.c_str() + 1), 0};
      if (auto slash = t.find('/'); slash != t.npos) { texture.stride = std::atoi(t.c_str() + slash + 1); }
      s->textures.push_back(texture);
    }
    std::istringstream lines(s->code);
    std::string outputs;
    for (std::string line; std::getline(lines, line);) {
      if (line.starts_with("struct ")) { outputs.clear(); }
      if (auto at = line.find("@location("); at != line.npos) { outputs += (char)std::atoi(line.c_str() + at + 10); }
      if (!line.starts_with("@binding(")) { continue; }
      VkShaderEXT_T::binding_t b{(std::uint32_t)std::atoi(line.c_str() + 9), VkShaderEXT_T::uniform};
      if (line.contains("var<storage, read_write>")) { b.kind = VkShaderEXT_T::storage_write; }
      else if (line.contains("var<storage, read>")) { b.kind = VkShaderEXT_T::storage_read; }
      else if (line.contains("texture_storage_2d<")) {
        b.kind = VkShaderEXT_T::image;
        b.format = line.contains("rgba16float") ? WGPUTextureFormat_RGBA16Float : line.contains("rg16float") ? WGPUTextureFormat_RG16Float :
          line.contains("r32float") ? WGPUTextureFormat_R32Float : WGPUTextureFormat_RGBA8Unorm;
        b.access = line.contains("read_write") ? WGPUStorageTextureAccess_ReadWrite : WGPUStorageTextureAccess_WriteOnly;
      }
      else if (line.contains(": texture_2d<")) { b.kind = VkShaderEXT_T::texture; }
      else if (line.contains(": sampler")) { b.kind = VkShaderEXT_T::sampler; }
      s->bindings.push_back(b);
    }
    // what a fragment shader returns: the struct named after ->
    if (auto entry = s->code.find("@fragment"); entry != s->code.npos) {
      auto arrow = s->code.find("->", entry), brace = s->code.find('{', entry);
      if (arrow != s->code.npos && arrow < brace) {
        auto name = s->code.substr(arrow + 3, brace - arrow - 3);
        while (!name.empty() && std::isspace((unsigned char)name.back())) { name.pop_back(); }
        if (auto from = s->code.find("struct " + name + "\n"); from != s->code.npos) {
          const auto body = s->code.substr(from, s->code.find("};", from) - from);
          for (std::size_t at = 0; (at = body.find("@location(", at)) != body.npos; at += 10) { s->outputs |= 1u << std::atoi(body.c_str() + at + 10); }
        }
      }
    }
  }

  //------------------------------------------------------- showing a frame

  // The canvas in the chain's size. That empties it: only right before a frame is drawn, or it is seen empty while the
  // window changes size. Until then the browser stretches the last picture
  void open_canvas(VkSwapchainKHR chain) {
    if (chain->web) { return; }
    emscripten_set_canvas_element_size("#canvas", chain->size.x, chain->size.y);
    static WGPUSurface canvas = [] {
      WGPUSurfaceDescriptorFromCanvasHTMLSelector from = {};
      from.chain.sType = WGPUSType_SurfaceDescriptorFromCanvasHTMLSelector;
      from.selector = "#canvas";
      WGPUSurfaceDescriptor d = {};
      d.nextInChain = &from.chain;
      return wgpuInstanceCreateSurface(wgpuCreateInstance(nullptr), &d);
    }();
    WGPUSwapChainDescriptor d = {};
    d.usage = WGPUTextureUsage_RenderAttachment;
    d.format = chain->image.info.format == VK_FORMAT_B8G8R8A8_SRGB ? WGPUTextureFormat_BGRA8Unorm : WGPUTextureFormat_RGBA8Unorm;
    d.width = chain->size.x;
    d.height = chain->size.y;
    d.presentMode = WGPUPresentMode_Fifo;
    chain->web = wgpuDeviceCreateSwapChain(device, canvas, &d);
    fan_web_js_canvas_srgb(chain->web, device);
  }

  // Frames are drawn when the browser comes for one. The canvas is the page's, all of this but show() on its thread
  struct screen_t {
    double asked_at = 0;  // when the browser came for the last frame and when it was drawn, for the drawing thread once done
    double drawn_at = 0;
    // Late frames follow every refresh of the screen, also those without a frame: one that came too late would hide when
    // the next is
    std::atomic<bool> follow = false;
    std::atomic<double> period = 0; // between two refreshes, 0: not known
    bool waits = false, asked = false; // a frame for the browser, and the browser for its next refresh
    double refresh_at = 0;
    std::uint32_t done = 0;   // frames shown, the drawing thread waits on it
    std::uint32_t wanted = 0;
    std::vector<command_t> commands;
    VkSwapchainKHR chain = VK_NULL_HANDLE;

    void ask() {
      if (!std::exchange(asked, true)) {
        emscripten_request_animation_frame([](double, void* d) -> bool {
          ((screen_t*)d)->refresh();
          return false;
        }, this);
      }
    }
    void refresh() {
      double now = emscripten_get_now(), passed = refresh_at ? now - refresh_at : 0;
      if (passed > 2 && passed < 100) {
        double was = period.load(std::memory_order_relaxed);
        period.store(was ? was + (passed - was) * 0.1 : passed, std::memory_order_relaxed);
      }
      if (waits) {
        asked_at = now;
        finish();
      }
      asked = false;
      refresh_at = 0;
      if (follow.load(std::memory_order_relaxed)) {
        refresh_at = now;
        ask();
      }
    }
    void finish() {
      waits = false;
      if (done == wanted) { return; }
      // one frame that failed is skipped. Not answered, the drawing thread waited for it for good
      fan::graphics::page_try("drawing a frame", [](void* p) {
        auto& s = *(screen_t*)p;
        open_canvas(s.chain);
        run_commands(s.commands, s.chain);
        fan_web_js_canvas_watch(s.chain->web, device);
      }, this);
      commands.clear();
      drawn_at = emscripten_get_now();
      __atomic_store_n(&done, wanted, __ATOMIC_RELEASE);
      emscripten_futex_wake(&done, 1);
    }
  } screen;

  void show(fan::window_t& window) {
    auto& p = screen;
    auto look = [&] {
      fan_web_poll_motion([](void* w, int key, bool mouse_button, bool down) {
        if (auto& told = static_cast<fan::window_t*>(w)->key_while_waiting) { told(key, mouse_button, down); }
      }, &window);
      window.while_waiting();
    };
    static double woken = 0;
    static f32_t work = 0; // the longest of late, it goes down slowly
    if (woken) {
      window.frame_work_ms = (f32_t)(emscripten_get_now() - woken);
      work = std::max(window.frame_work_ms, work * 0.99f);
    }
    std::uint32_t before = p.done;
    p.wanted = before + 1;
    on_page([&p] {
      p.waits = true;
      p.ask();
    }, false);
    // a tab that can't be seen gets no refreshes: it is drawn all the same, what it uploads is needed later, but slower
    while (__atomic_load_n(&p.done, __ATOMIC_ACQUIRE) == before) {
      if (window.while_waiting) {
        for (int waited = 0; waited < 100 && __atomic_load_n(&p.done, __ATOMIC_ACQUIRE) == before; waited += 4) {
          emscripten_futex_wait(&p.done, before, 4);
          look();
        }
      }
      else { emscripten_futex_wait(&p.done, before, 100); }
      if (__atomic_load_n(&p.done, __ATOMIC_ACQUIRE) == before) {
        on_page([&p] { if (fan_web_js_hidden()) { p.finish(); } });
      }
    }
    window.frame_drawn_ns = (std::uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count() - (std::uint64_t)(std::max(0.0, emscripten_get_now() - p.drawn_at) * 1e6);
    // Begin as late as the frame can. Too late costs a whole refresh, so each time it happens they begin earlier for a while
    static double due = 0;
    static f32_t reserve = 4;
    double period = p.period.load(std::memory_order_relaxed);
    if (due && period) { reserve = p.asked_at - due > period * 0.5 ? std::min(reserve + 2.f, 16.f) : std::max(reserve - 0.003f, 4.f); }
    due = 0;
    if (!window.late_frames) { p.period.store(0, std::memory_order_relaxed); }
    else if (p.follow.load(std::memory_order_relaxed) && period) {
      due = p.asked_at + period;
      for (double left; (left = due - work * 1.3 - reserve - emscripten_get_now()) > 0.5;) {
        emscripten_futex_wait(&p.done, p.done, std::min(left, 4.0));
        if (window.while_waiting) { look(); }
      }
    }
    p.follow.store(window.late_frames, std::memory_order_relaxed);
    woken = emscripten_get_now();
  }

  void open_device() {
    if (device) { return; }
    on_page([] {
      device = emscripten_webgpu_get_device();
      queue = wgpuDeviceGetQueue(device);
    });
  }

  template <typename T> VkResult list_out(const std::vector<T>& have, std::uint32_t* count, T* out) {
    if (!out) { *count = have.size(); return VK_SUCCESS; }
    *count = std::min<std::uint32_t>(*count, have.size());
    std::copy_n(have.begin(), *count, out);
    return *count < have.size() ? VK_INCOMPLETE : VK_SUCCESS;
  }

  int some_gpu, some_device, some_queue, some_instance;
  VkSurfaceKHR_T surface;
}

namespace fan::graphics {
  void* web_device() {
    open_device();
    return device;
  }
  void* web_image_view(void* view) {
    static VkImage_T image;
    wgpuTextureViewReference((WGPUTextureView)view);
    return new VkImageView_T{&image, {}, {}, (WGPUTextureView)view, ++last_id};
  }
}

//------------------------------------------------------- Vulkan

extern "C" {

// ---- the program's start
VkResult vkCreateInstance(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* out) { *out = (VkInstance)&some_instance; return VK_SUCCESS; }
void vkDestroyInstance(VkInstance, const VkAllocationCallbacks*) {}
VkResult vkEnumerateInstanceLayerProperties(uint32_t* n, VkLayerProperties*) { *n = 0; return VK_SUCCESS; }
VkResult vkEnumeratePhysicalDevices(VkInstance, uint32_t* n, VkPhysicalDevice* out) { return list_out<VkPhysicalDevice>({(VkPhysicalDevice)&some_gpu}, n, out); }
VkResult vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char*, uint32_t* n, VkExtensionProperties* out) {
  std::vector<VkExtensionProperties> have;
  for (const char* name : {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME, "VK_EXT_shader_object", "VK_KHR_push_descriptor",
      "VK_KHR_dynamic_rendering", "VK_EXT_extended_dynamic_state3", "VK_EXT_vertex_input_dynamic_state"}) {
    VkExtensionProperties e{};
    std::strcpy(e.extensionName, name);
    have.push_back(e);
  }
  return list_out(have, n, out);
}
void vkGetPhysicalDeviceFeatures(VkPhysicalDevice, VkPhysicalDeviceFeatures* f) {
  *f = {};
  f->samplerAnisotropy = VK_TRUE;
  open_device();
  on_page([f] { f->dualSrcBlend = fan_web_js_dual_source(device); });
}
void vkGetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties* p) {
  *p = {};
  p->apiVersion = VK_API_VERSION_1_4;
  p->deviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER;
  std::strcpy(p->deviceName, "WebGPU");
  auto& l = p->limits;
  l.maxImageDimension2D = 8192;
  l.maxUniformBufferRange = 65536;
  l.maxStorageBufferRange = 128 << 20;
  l.maxPushConstantsSize = push_size;
  l.maxMemoryAllocationCount = 4096;
  l.maxSamplerAnisotropy = 16;
  l.minUniformBufferOffsetAlignment = l.minStorageBufferOffsetAlignment = 256;
  l.minMemoryMapAlignment = 64;
  l.optimalBufferCopyOffsetAlignment = l.optimalBufferCopyRowPitchAlignment = 4;
  l.bufferImageGranularity = 1;
  l.nonCoherentAtomSize = 1;
  l.maxColorAttachments = 8;
  l.maxViewports = 1;
  l.timestampPeriod = 1;
  l.framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
}
void vkGetPhysicalDeviceProperties2(VkPhysicalDevice d, VkPhysicalDeviceProperties2* p) { vkGetPhysicalDeviceProperties(d, &p->properties); }
void vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t* n, VkQueueFamilyProperties* out) {
  VkQueueFamilyProperties q{};
  q.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
  q.queueCount = 1;
  list_out<VkQueueFamilyProperties>({q}, n, out);
}
void vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* p) {
  *p = {};
  p->memoryTypeCount = 4;
  p->memoryHeapCount = 2;
  p->memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
  p->memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 1};
  p->memoryTypes[2] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1};
  p->memoryTypes[3] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1};
  p->memoryHeaps[0] = {2ull << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  p->memoryHeaps[1] = {256 << 20, 0}; // an eighth of it at a time is taken from the page's memory
}
void vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties2* p) { vkGetPhysicalDeviceMemoryProperties(d, &p->memoryProperties); }
void vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice, VkFormat f, VkFormatProperties* p) {
  *p = {};
  if (to_web(f) == WGPUTextureFormat_Undefined) { return; }
  p->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
    (is_depth(f) ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) | (can_store(f) ? VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT : 0);
}
VkResult vkCreateDevice(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice* out) {
  open_device();
  *out = (VkDevice)&some_device;
  return VK_SUCCESS;
}
void vkDestroyDevice(VkDevice, const VkAllocationCallbacks*) {}
void vkGetDeviceQueue(VkDevice, uint32_t, uint32_t, VkQueue* out) { *out = (VkQueue)&some_queue; }

// ---- the window
const char** glfwGetRequiredInstanceExtensions(uint32_t* n) { *n = 0; return nullptr; }
int glfwVulkanSupported() { return 1; }
VkResult glfwCreateWindowSurface(VkInstance, GLFWwindow* window, const VkAllocationCallbacks*, VkSurfaceKHR* out) {
  surface.window = window;
  *out = &surface;
  return VK_SUCCESS;
}
void vkDestroySurfaceKHR(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks*) {}
VkResult vkGetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* out) { *out = VK_TRUE; return VK_SUCCESS; }
VkResult vkGetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR s, VkSurfaceCapabilitiesKHR* c) {
  int w = 1, h = 1;
  glfwGetFramebufferSize(s->window, &w, &h);
  *c = {};
  c->minImageCount = c->maxImageCount = 1; // the canvas has one picture at a time
  c->currentExtent = {(uint32_t)std::max(w, 1), (uint32_t)std::max(h, 1)};
  c->minImageExtent = {1, 1};
  c->maxImageExtent = {8192, 8192};
  c->maxImageArrayLayers = 1;
  c->supportedTransforms = c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  c->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  return VK_SUCCESS;
}
VkResult vkGetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* n, VkSurfaceFormatKHR* out) {
  static const bool bgra = [] {
    bool is = false;
    on_page([&] { is = fan_web_js_canvas_bgra(); });
    return is;
  }();
  return list_out<VkSurfaceFormatKHR>({{bgra ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}}, n, out);
}
VkResult vkGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* n, VkPresentModeKHR* out) {
  return list_out<VkPresentModeKHR>({VK_PRESENT_MODE_FIFO_KHR}, n, out);
}
VkResult vkCreateSwapchainKHR(VkDevice, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks*, VkSwapchainKHR* out) {
  auto* chain = new VkSwapchainKHR_T;
  chain->size = fan::vec2i(info->imageExtent.width, info->imageExtent.height);
  chain->image.canvas = true;
  chain->image.info.format = info->imageFormat;
  chain->image.info.extent = {info->imageExtent.width, info->imageExtent.height, 1};
  *out = chain;
  return VK_SUCCESS;
}
void vkDestroySwapchainKHR(VkDevice, VkSwapchainKHR chain, const VkAllocationCallbacks*) {
  if (chain) { later([chain] { if (chain->web) { wgpuSwapChainRelease(chain->web); } delete chain; }); }
}
VkResult vkGetSwapchainImagesKHR(VkDevice, VkSwapchainKHR chain, uint32_t* n, VkImage* out) { return list_out<VkImage>({&chain->image}, n, out); }
VkResult vkAcquireNextImageKHR(VkDevice, VkSwapchainKHR chain, uint64_t, VkSemaphore, VkFence, uint32_t* out) {
  *out = 0;
  int w = 0, h = 0;
  glfwGetFramebufferSize(surface.window, &w, &h);
  return w > 0 && h > 0 && fan::vec2i(w, h) != chain->size ? VK_ERROR_OUT_OF_DATE_KHR : VK_SUCCESS;
}
VkResult vkQueueSubmit(VkQueue, uint32_t n, const VkSubmitInfo* infos, VkFence) {
  std::lock_guard<std::mutex> guard(submit_mutex);
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t k = 0; k < infos[i].commandBufferCount; ++k) {
      auto* c = infos[i].pCommandBuffers[k];
      if (c->shows) {
        for (auto& f : c->commands) { screen.commands.push_back(f); }
        continue;
      }
      if (!c->commands.empty()) { on_page([c] { run_commands(c->commands); }); }
    }
  }
  return VK_SUCCESS;
}
VkResult vkQueuePresentKHR(VkQueue, const VkPresentInfoKHR* info) {
  screen.chain = info->pSwapchains[0];
  show(*(fan::window_t*)glfwGetWindowUserPointer(surface.window));
  return VK_SUCCESS;
}
VkResult vkQueueWaitIdle(VkQueue) { return VK_SUCCESS; }
VkResult vkDeviceWaitIdle(VkDevice) { return VK_SUCCESS; }

// ---- waiting: everything is done once it was submitted
VkResult vkCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* out) { *out = new VkFence_T; return VK_SUCCESS; }
void vkDestroyFence(VkDevice, VkFence f, const VkAllocationCallbacks*) { delete f; }
VkResult vkResetFences(VkDevice, uint32_t, const VkFence*) { return VK_SUCCESS; }
VkResult vkWaitForFences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) { return VK_SUCCESS; }
VkResult vkGetFenceStatus(VkDevice, VkFence) { return VK_SUCCESS; }
VkResult vkCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore* out) { *out = new VkSemaphore_T; return VK_SUCCESS; }
void vkDestroySemaphore(VkDevice, VkSemaphore s, const VkAllocationCallbacks*) { delete s; }
VkResult vkCreateQueryPool(VkDevice, const VkQueryPoolCreateInfo*, const VkAllocationCallbacks*, VkQueryPool* out) { *out = VK_NULL_HANDLE; return VK_SUCCESS; }
void vkDestroyQueryPool(VkDevice, VkQueryPool, const VkAllocationCallbacks*) {}
VkResult vkGetQueryPoolResults(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkQueryResultFlags) { return VK_NOT_READY; }
VkResult vkCreatePipelineCache(VkDevice, const VkPipelineCacheCreateInfo*, const VkAllocationCallbacks*, VkPipelineCache* out) { *out = VK_NULL_HANDLE; return VK_SUCCESS; }
void vkDestroyPipelineCache(VkDevice, VkPipelineCache, const VkAllocationCallbacks*) {}
VkResult vkGetPipelineCacheData(VkDevice, VkPipelineCache, size_t* n, void*) { *n = 0; return VK_SUCCESS; }

// ---- memory
VkResult vkAllocateMemory(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* out) {
  auto* m = new VkDeviceMemory_T{nullptr, info->allocationSize, info->memoryTypeIndex == 2};
  if (info->memoryTypeIndex != 0 && !(m->data = (std::uint8_t*)std::calloc(1, info->allocationSize))) {
    delete m;
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  *out = m;
  return VK_SUCCESS;
}
void vkFreeMemory(VkDevice, VkDeviceMemory m, const VkAllocationCallbacks*) {
  if (!m) { return; }
  for (auto* b : m->buffers) { b->memory = VK_NULL_HANDLE; }
  std::free(m->data);
  delete m;
}
VkResult vkMapMemory(VkDevice, VkDeviceMemory m, VkDeviceSize at, VkDeviceSize, VkMemoryMapFlags, void** out) { *out = m->data + at; return VK_SUCCESS; }
void vkUnmapMemory(VkDevice, VkDeviceMemory) {}
VkResult vkFlushMappedMemoryRanges(VkDevice, uint32_t n, const VkMappedMemoryRange* r) {
  for (; n--; ++r) {
    const auto end = r->size == VK_WHOLE_SIZE ? r->memory->size : r->offset + r->size;
    for (auto* b : r->memory->buffers) {
      const auto from = std::max(r->offset, b->at), to = std::min(end, b->at + b->size);
      if (from < to) { wrote(b, from - b->at, to - from); }
    }
  }
  return VK_SUCCESS;
}
VkResult vkInvalidateMappedMemoryRanges(VkDevice, uint32_t, const VkMappedMemoryRange*) { return VK_SUCCESS; }

VkResult vkCreateBuffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*, VkBuffer* out) {
  *out = new VkBuffer_T;
  (*out)->size = info->size;
  return VK_SUCCESS;
}
void vkDestroyBuffer(VkDevice, VkBuffer b, const VkAllocationCallbacks*) {
  if (b) {
    if (b->memory) { std::erase(b->memory->buffers, b); }
    b->memory = VK_NULL_HANDLE;
    later([b] { if (b->web) { wgpuBufferDestroy(b->web); wgpuBufferRelease(b->web); } delete b; });
  }
}
void vkGetBufferMemoryRequirements(VkDevice, VkBuffer b, VkMemoryRequirements* r) { *r = {(b->size + 255) & ~255ull, 256, 15}; }
void vkGetBufferMemoryRequirements2(VkDevice d, const VkBufferMemoryRequirementsInfo2* i, VkMemoryRequirements2* r) { vkGetBufferMemoryRequirements(d, i->buffer, &r->memoryRequirements); }
void vkGetDeviceBufferMemoryRequirements(VkDevice, const VkDeviceBufferMemoryRequirements* i, VkMemoryRequirements2* r) { r->memoryRequirements = {(i->pCreateInfo->size + 255) & ~255ull, 256, 15}; }
VkResult vkBindBufferMemory(VkDevice, VkBuffer b, VkDeviceMemory m, VkDeviceSize at) { b->memory = m; b->at = at; m->buffers.push_back(b); return VK_SUCCESS; }
VkResult vkBindBufferMemory2(VkDevice d, uint32_t n, const VkBindBufferMemoryInfo* i) {
  for (; n--; ++i) { vkBindBufferMemory(d, i->buffer, i->memory, i->memoryOffset); }
  return VK_SUCCESS;
}
VkDeviceAddress vkGetBufferDeviceAddress(VkDevice, const VkBufferDeviceAddressInfo*) { return 0; }

VkResult vkCreateImage(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* out) {
  *out = new VkImage_T;
  (*out)->info = *info;
  return VK_SUCCESS;
}
void vkDestroyImage(VkDevice, VkImage i, const VkAllocationCallbacks*) {
  if (i && !i->canvas) { later([i] { if (i->web) { wgpuTextureDestroy(i->web); wgpuTextureRelease(i->web); } delete i; }); }
}
// a token size: the picture's real memory is WebGPU's
void vkGetImageMemoryRequirements(VkDevice, VkImage, VkMemoryRequirements* r) { *r = {256, 256, 1}; }
void vkGetImageMemoryRequirements2(VkDevice d, const VkImageMemoryRequirementsInfo2* i, VkMemoryRequirements2* r) { vkGetImageMemoryRequirements(d, i->image, &r->memoryRequirements); }
void vkGetDeviceImageMemoryRequirements(VkDevice, const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2* r) { r->memoryRequirements = {256, 256, 1}; }
VkResult vkBindImageMemory(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) { return VK_SUCCESS; }
VkResult vkBindImageMemory2(VkDevice, uint32_t, const VkBindImageMemoryInfo*) { return VK_SUCCESS; }
VkResult vkCreateImageView(VkDevice, const VkImageViewCreateInfo* info, const VkAllocationCallbacks*, VkImageView* out) {
  *out = new VkImageView_T{info->image, info->format, info->subresourceRange};
  return VK_SUCCESS;
}
void vkDestroyImageView(VkDevice, VkImageView v, const VkAllocationCallbacks*) {
  if (v) { later([v] { if (v->web) { wgpuTextureViewRelease(v->web); } delete v; }); }
}
VkResult vkCreateSampler(VkDevice, const VkSamplerCreateInfo* info, const VkAllocationCallbacks*, VkSampler* out) {
  *out = new VkSampler_T{*info};
  return VK_SUCCESS;
}
void vkDestroySampler(VkDevice, VkSampler s, const VkAllocationCallbacks*) {
  if (s) { later([s] { if (s->web) { wgpuSamplerRelease(s->web); } delete s; }); }
}

// ---- shaders and pipelines
VkResult vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks*, VkShaderModule* out) {
  *out = new VkShaderModule_T;
  load_shader(*out, info->pCode, info->codeSize);
  return VK_SUCCESS;
}
void vkDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {} // pipelines made with it go on using it
VkResult vkCreateShadersEXT(VkDevice, uint32_t n, const VkShaderCreateInfoEXT* infos, const VkAllocationCallbacks*, VkShaderEXT* out) {
  for (uint32_t i = 0; i < n; ++i) {
    out[i] = new VkShaderEXT_T;
    load_shader(out[i], infos[i].pCode, infos[i].codeSize);
  }
  return VK_SUCCESS;
}
void vkDestroyShaderEXT(VkDevice, VkShaderEXT s, const VkAllocationCallbacks*) {
  if (s) { later([s] { if (s->web) { wgpuShaderModuleRelease(s->web); } delete s; }); }
}
VkResult vkCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo* info, const VkAllocationCallbacks*, VkDescriptorSetLayout* out) {
  *out = new VkDescriptorSetLayout_T;
  for (uint32_t i = 0; i < info->bindingCount; ++i) { (*out)->bindings.push_back({info->pBindings[i].binding, info->pBindings[i].descriptorCount}); }
  return VK_SUCCESS;
}
void vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout l, const VkAllocationCallbacks*) { delete l; }
VkResult vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout* out) { *out = new VkPipelineLayout_T; return VK_SUCCESS; }
void vkDestroyPipelineLayout(VkDevice, VkPipelineLayout l, const VkAllocationCallbacks*) { delete l; }
VkResult vkCreateDescriptorPool(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool* out) { *out = new VkDescriptorPool_T; return VK_SUCCESS; }
void vkDestroyDescriptorPool(VkDevice, VkDescriptorPool p, const VkAllocationCallbacks*) {
  if (!p) { return; }
  for (auto* s : p->sets) { delete s; }
  delete p;
}
VkResult vkAllocateDescriptorSets(VkDevice, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* out) {
  for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
    out[i] = new VkDescriptorSet_T;
    for (auto [binding, count] : info->pSetLayouts[i]->bindings) { out[i]->slots[binding].resize(count); }
    info->descriptorPool->sets.push_back(out[i]);
  }
  return VK_SUCCESS;
}
VkResult vkFreeDescriptorSets(VkDevice, VkDescriptorPool p, uint32_t n, const VkDescriptorSet* sets) {
  for (uint32_t i = 0; i < n; ++i) {
    std::erase(p->sets, sets[i]);
    delete sets[i];
  }
  return VK_SUCCESS;
}
static VkDescriptorSet_T::slot_t slot_from(const VkWriteDescriptorSet& w, uint32_t i) {
  VkDescriptorSet_T::slot_t s;
  if (w.pBufferInfo) { s.buffer = w.pBufferInfo[i].buffer; s.offset = w.pBufferInfo[i].offset; s.range = w.pBufferInfo[i].range; }
  else if (w.pImageInfo) { s.view = w.pImageInfo[i].imageView; s.sampler = w.pImageInfo[i].sampler; }
  return s;
}
void vkUpdateDescriptorSets(VkDevice, uint32_t n, const VkWriteDescriptorSet* writes, uint32_t, const VkCopyDescriptorSet*) {
  for (; n--; ++writes) {
    auto& slots = writes->dstSet->slots[writes->dstBinding];
    if (slots.size() < writes->dstArrayElement + writes->descriptorCount) { slots.resize(writes->dstArrayElement + writes->descriptorCount); }
    for (uint32_t i = 0; i < writes->descriptorCount; ++i) { slots[writes->dstArrayElement + i] = slot_from(*writes, i); }
  }
}
VkResult vkCreateGraphicsPipelines(VkDevice, VkPipelineCache, uint32_t n, const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks*, VkPipeline* out) {
  for (uint32_t i = 0; i < n; ++i) {
    const auto& info = infos[i];
    auto* p = new VkPipeline_T;
    auto& s = p->state;
    for (uint32_t k = 0; k < info.stageCount; ++k) {
      (info.pStages[k].stage == VK_SHADER_STAGE_VERTEX_BIT ? s.vertex : s.fragment) = info.pStages[k].module;
    }
    const auto& in = *info.pVertexInputState;
    s.input.buffers.assign(in.pVertexBindingDescriptions, in.pVertexBindingDescriptions + in.vertexBindingDescriptionCount);
    s.input.parts.assign(in.pVertexAttributeDescriptions, in.pVertexAttributeDescriptions + in.vertexAttributeDescriptionCount);
    s.topology = info.pInputAssemblyState->topology;
    s.cull = info.pRasterizationState->cullMode;
    s.front = info.pRasterizationState->frontFace;
    if (auto* d = info.pDepthStencilState) { s.depth_test = d->depthTestEnable; s.depth_write = d->depthWriteEnable; s.depth_compare = d->depthCompareOp; }
    for (uint32_t k = 0; info.pColorBlendState && k < info.pColorBlendState->attachmentCount && k < 8; ++k) {
      const auto& b = info.pColorBlendState->pAttachments[k];
      s.blend[k] = b.blendEnable;
      s.mask[k] = b.colorWriteMask;
      s.equation[k] = {b.srcColorBlendFactor, b.dstColorBlendFactor, b.colorBlendOp, b.srcAlphaBlendFactor, b.dstAlphaBlendFactor, b.alphaBlendOp};
    }
    out[i] = p;
  }
  return VK_SUCCESS;
}
void vkDestroyPipeline(VkDevice, VkPipeline p, const VkAllocationCallbacks*) { if (p) { later([p] { delete p; }); } }
VkResult vkCreateRenderPass(VkDevice, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks*, VkRenderPass* out) {
  *out = new VkRenderPass_T{{info->pAttachments, info->pAttachments + info->attachmentCount}};
  return VK_SUCCESS;
}
void vkDestroyRenderPass(VkDevice, VkRenderPass p, const VkAllocationCallbacks*) { delete p; }
VkResult vkCreateFramebuffer(VkDevice, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks*, VkFramebuffer* out) {
  *out = new VkFramebuffer_T{{info->pAttachments, info->pAttachments + info->attachmentCount}};
  return VK_SUCCESS;
}
void vkDestroyFramebuffer(VkDevice, VkFramebuffer f, const VkAllocationCallbacks*) { delete f; }

// ---- commands
VkResult vkCreateCommandPool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool* out) { *out = new VkCommandPool_T; return VK_SUCCESS; }
void vkDestroyCommandPool(VkDevice, VkCommandPool p, const VkAllocationCallbacks*) {
  if (!p) { return; }
  for (auto* c : p->buffers) { delete c; }
  delete p;
}
VkResult vkBeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo*) { c->commands.clear(); c->shows = false; return VK_SUCCESS; }
VkResult vkEndCommandBuffer(VkCommandBuffer) { return VK_SUCCESS; }
VkResult vkResetCommandBuffer(VkCommandBuffer c, VkCommandBufferResetFlags) { return vkBeginCommandBuffer(c, nullptr); }
VkResult vkResetCommandPool(VkDevice, VkCommandPool p, VkCommandPoolResetFlags) {
  for (auto* c : p->buffers) { vkBeginCommandBuffer(c, nullptr); }
  return VK_SUCCESS;
}
VkResult vkAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* out) {
  for (uint32_t i = 0; i < info->commandBufferCount; ++i) { info->commandPool->buffers.push_back(out[i] = new VkCommandBuffer_T); }
  return VK_SUCCESS;
}
void vkFreeCommandBuffers(VkDevice, VkCommandPool p, uint32_t n, const VkCommandBuffer* buffers) {
  for (uint32_t i = 0; i < n; ++i) { std::erase(p->buffers, buffers[i]); delete buffers[i]; }
}

void vkCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
  const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {}
void vkCmdPipelineBarrier2(VkCommandBuffer, const VkDependencyInfo*) {}
void vkCmdWriteTimestamp(VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t) {}
void vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}

void vkCmdCopyBuffer(VkCommandBuffer c, VkBuffer from, VkBuffer to, uint32_t n, const VkBufferCopy* parts) {
  add(c, [from, to, parts = std::vector(parts, parts + n)](run_t& r) {
    auto* data = from->host();
    if (data) { r.write_now(); }
    send(to);
    for (const auto& p : parts) {
      if (data && to->host()) { std::memcpy(to->host() + p.dstOffset, data + p.srcOffset, p.size); wrote(to, p.dstOffset, p.size); }
      else if (data) {
        if (p.size % 4 == 0) { wgpuQueueWriteBuffer(queue, to->web, p.dstOffset, data + p.srcOffset, p.size); }
        else {
          std::vector<std::uint8_t> padded(data + p.srcOffset, data + p.srcOffset + p.size);
          padded.resize((padded.size() + 3) & ~3ull);
          wgpuQueueWriteBuffer(queue, to->web, p.dstOffset, padded.data(), padded.size());
        }
      }
      else {
        send(from);
        r.end_pass();
        wgpuCommandEncoderCopyBufferToBuffer(r.encode(), from->web, p.srcOffset, to->web, p.dstOffset, (p.size + 3) & ~3ull);
      }
    }
  });
}
void vkCmdCopyBufferToImage(VkCommandBuffer c, VkBuffer from, VkImage to, VkImageLayout, uint32_t n, const VkBufferImageCopy* parts) {
  add(c, [from, to, parts = std::vector(parts, parts + n)](run_t& r) {
    auto texture = texture_of(to);
    auto* data = from->host();
    if (!texture || !data) { return say_once("a picture only comes from memory the program can write to"); }
    r.write_now();
    for (const auto& p : parts) {
      WGPUImageCopyTexture target = {};
      target.texture = texture;
      target.mipLevel = p.imageSubresource.mipLevel;
      target.origin = {(uint32_t)p.imageOffset.x, (uint32_t)p.imageOffset.y, p.imageSubresource.baseArrayLayer};
      target.aspect = WGPUTextureAspect_All;
      WGPUTextureDataLayout rows = {};
      rows.bytesPerRow = (p.bufferRowLength ? p.bufferRowLength : p.imageExtent.width) * bytes_of(to->info.format);
      rows.rowsPerImage = p.bufferImageHeight ? p.bufferImageHeight : p.imageExtent.height;
      WGPUExtent3D size = {p.imageExtent.width, p.imageExtent.height, 1};
      wgpuQueueWriteTexture(queue, &target, data + p.bufferOffset, (size_t)rows.bytesPerRow * p.imageExtent.height, &rows, &size);
    }
  });
}
void vkCmdCopyImageToBuffer(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*) { say_once("pictures can't be read back yet"); }
void vkCmdFillBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize at, VkDeviceSize size, uint32_t value) {
  add(c, [=](run_t& r) {
    const auto bytes = (size == VK_WHOLE_SIZE ? b->size - at : size) & ~3ull;
    r.write_now();
    send(b);
    std::vector<uint32_t> data(bytes / 4, value);
    if (b->host()) { std::memcpy(b->host() + at, data.data(), bytes); wrote(b, at, bytes); }
    else { wgpuQueueWriteBuffer(queue, b->web, at, data.data(), bytes); }
  });
}

static attachment_t attachment_from(const VkRenderingAttachmentInfo& a) { return {a.imageView, a.loadOp, a.storeOp, a.clearValue}; }
static void begin_pass(VkCommandBuffer c, std::vector<attachment_t> color, attachment_t depth, fan::vec2ui size) {
  for (const auto& a : color) { c->shows |= a.view && a.view->image->canvas; }
  add(c, [color = std::move(color), depth, size](run_t& r) { r.begin(color, &depth, size); });
}
void vkCmdBeginRendering(VkCommandBuffer c, const VkRenderingInfo* info) {
  std::vector<attachment_t> color;
  for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) { color.push_back(attachment_from(info->pColorAttachments[i])); }
  const auto* any = !color.empty() && color[0].view ? color[0].view : nullptr;
  const fan::vec2ui size = any ? fan::vec2ui(std::max(1u, any->image->info.extent.width >> any->range.baseMipLevel), std::max(1u, any->image->info.extent.height >> any->range.baseMipLevel))
                               : fan::vec2ui(info->renderArea.extent.width, info->renderArea.extent.height);
  begin_pass(c, std::move(color), info->pDepthAttachment ? attachment_from(*info->pDepthAttachment) : attachment_t{}, size);
}
void vkCmdEndRendering(VkCommandBuffer c) { add(c, [](run_t& r) { r.end_pass(); }); }
void vkCmdBeginRenderPass(VkCommandBuffer c, const VkRenderPassBeginInfo* info, VkSubpassContents) {
  std::vector<attachment_t> color;
  for (std::size_t i = 0; i < info->framebuffer->views.size(); ++i) {
    const auto& a = info->renderPass->attachments[i];
    color.push_back({info->framebuffer->views[i], a.loadOp, a.storeOp, i < info->clearValueCount ? info->pClearValues[i] : VkClearValue{}});
  }
  begin_pass(c, std::move(color), {}, fan::vec2ui(info->renderArea.extent.width, info->renderArea.extent.height));
}
void vkCmdEndRenderPass(VkCommandBuffer c) { vkCmdEndRendering(c); }

void vkCmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint, VkPipeline p) { add(c, [p](run_t& r) { r.state = p->state; }); }
void vkCmdBindShadersEXT(VkCommandBuffer c, uint32_t n, const VkShaderStageFlagBits* stages, const VkShaderEXT* shaders) {
  for (uint32_t i = 0; i < n; ++i) {
    add(c, [stage = stages[i], s = shaders ? shaders[i] : VK_NULL_HANDLE](run_t& r) {
      if (stage == VK_SHADER_STAGE_VERTEX_BIT) { r.state.vertex = s; }
      else if (stage == VK_SHADER_STAGE_FRAGMENT_BIT) { r.state.fragment = s; }
      else if (stage == VK_SHADER_STAGE_COMPUTE_BIT) { r.compute = s; }
    });
  }
}
void vkCmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint point, VkPipelineLayout, uint32_t first, uint32_t n, const VkDescriptorSet* sets, uint32_t, const uint32_t*) {
  if (first || !n) { return; }
  add(c, [which = point == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0, set = sets[0]](run_t& r) { r.sets[which] = set; r.pushed_slots.clear(); });
}
void vkCmdPushDescriptorSet(VkCommandBuffer c, VkPipelineBindPoint point, VkPipelineLayout, uint32_t, uint32_t n, const VkWriteDescriptorSet* writes) {
  std::vector<std::pair<uint32_t, VkDescriptorSet_T::slot_t>> slots;
  for (uint32_t i = 0; i < n; ++i) { slots.push_back({writes[i].dstBinding, slot_from(writes[i], 0)}); }
  add(c, [which = point == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0, slots = std::move(slots)](run_t& r) {
    r.sets[which] = VK_NULL_HANDLE;
    for (const auto& [at, s] : slots) { r.pushed_slots[at] = s; }
  });
}
void vkCmdPushConstants(VkCommandBuffer c, VkPipelineLayout, VkShaderStageFlags, uint32_t at, uint32_t size, const void* data) {
  std::array<std::uint8_t, push_size> copy;
  if (at + size > push_size) { return; }
  std::memcpy(copy.data(), data, size);
  add(c, [at, size, copy](run_t& r) { std::memcpy(r.push.data() + at, copy.data(), size); r.push_changed = true; });
}
void vkCmdBindVertexBuffers(VkCommandBuffer c, uint32_t first, uint32_t n, const VkBuffer* buffers, const VkDeviceSize* at) {
  for (uint32_t i = 0; i < n && first + i < 4; ++i) { add(c, [slot = first + i, b = buffers[i], at = at[i]](run_t& r) { r.vertex_buffers[slot] = {b, at}; }); }
}
void vkCmdSetViewport(VkCommandBuffer c, uint32_t, uint32_t, const VkViewport* v) { add(c, [v = *v](run_t& r) { r.viewport = v; }); }
void vkCmdSetScissor(VkCommandBuffer c, uint32_t, uint32_t, const VkRect2D* s) { add(c, [s = *s](run_t& r) { r.scissor = s; }); }
void vkCmdSetViewportWithCount(VkCommandBuffer c, uint32_t n, const VkViewport* v) { vkCmdSetViewport(c, 0, n, v); }
void vkCmdSetScissorWithCount(VkCommandBuffer c, uint32_t n, const VkRect2D* s) { vkCmdSetScissor(c, 0, n, s); }
void vkCmdDraw(VkCommandBuffer c, uint32_t vertices, uint32_t instances, uint32_t first_vertex, uint32_t first_instance) {
  add(c, [=](run_t& r) { r.draw(vertices, instances, first_vertex, first_instance); });
}
void vkCmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { add(c, [=](run_t& r) { r.dispatch(x, y, z); }); }

void vkCmdSetVertexInputEXT(VkCommandBuffer c, uint32_t n, const VkVertexInputBindingDescription2EXT* buffers, uint32_t m, const VkVertexInputAttributeDescription2EXT* parts) {
  vertex_input_t in;
  for (uint32_t i = 0; i < n; ++i) { in.buffers.push_back({buffers[i].binding, buffers[i].stride, buffers[i].inputRate}); }
  for (uint32_t i = 0; i < m; ++i) { in.parts.push_back({parts[i].location, parts[i].binding, parts[i].format, parts[i].offset}); }
  add(c, [in = std::move(in)](run_t& r) { r.state.input = in; });
}
#define fan_set_each(name, type, member) \
  void name(VkCommandBuffer c, uint32_t first, uint32_t n, const type* v) { \
    for (uint32_t i = 0; i < n && first + i < 8; ++i) { add(c, [at = first + i, v = v[i]](run_t& r) { r.state.member[at] = v; }); } \
  }
fan_set_each(vkCmdSetColorBlendEnableEXT, VkBool32, blend)
fan_set_each(vkCmdSetColorBlendEquationEXT, VkColorBlendEquationEXT, equation)
fan_set_each(vkCmdSetColorWriteMaskEXT, VkColorComponentFlags, mask)
#undef fan_set_each
#define fan_set(name, type, member) void name(VkCommandBuffer c, type v) { add(c, [v](run_t& r) { r.state.member = v; }); }
fan_set(vkCmdSetPrimitiveTopology, VkPrimitiveTopology, topology)
fan_set(vkCmdSetCullMode, VkCullModeFlags, cull)
fan_set(vkCmdSetFrontFace, VkFrontFace, front)
fan_set(vkCmdSetDepthTestEnable, VkBool32, depth_test)
fan_set(vkCmdSetDepthWriteEnable, VkBool32, depth_write)
fan_set(vkCmdSetDepthCompareOp, VkCompareOp, depth_compare)
#undef fan_set
// always as the browser has them, fan never sets anything else
#define fan_ignored(name, ...) void name(VkCommandBuffer, __VA_ARGS__) {}
fan_ignored(vkCmdSetRasterizerDiscardEnable, VkBool32)
fan_ignored(vkCmdSetPolygonModeEXT, VkPolygonMode)
fan_ignored(vkCmdSetDepthBoundsTestEnable, VkBool32)
fan_ignored(vkCmdSetDepthBiasEnable, VkBool32)
fan_ignored(vkCmdSetStencilTestEnable, VkBool32)
fan_ignored(vkCmdSetStencilOp, VkStencilFaceFlags, VkStencilOp, VkStencilOp, VkStencilOp, VkCompareOp)
fan_ignored(vkCmdSetPrimitiveRestartEnable, VkBool32)
fan_ignored(vkCmdSetAlphaToCoverageEnableEXT, VkBool32)
fan_ignored(vkCmdSetRasterizationSamplesEXT, VkSampleCountFlagBits)
fan_ignored(vkCmdSetSampleMaskEXT, VkSampleCountFlagBits, const VkSampleMask*)
#undef fan_ignored

PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice, const char* name) {
  static const std::map<std::string_view, PFN_vkVoidFunction> functions = {
  #define fan_named(f) {#f, (PFN_vkVoidFunction)f}
    fan_named(vkCreateShadersEXT), fan_named(vkDestroyShaderEXT), fan_named(vkCmdBindShadersEXT), fan_named(vkCmdSetVertexInputEXT),
    fan_named(vkCmdSetColorBlendEnableEXT), fan_named(vkCmdSetColorBlendEquationEXT), fan_named(vkCmdSetColorWriteMaskEXT),
    fan_named(vkCmdSetRasterizerDiscardEnable), fan_named(vkCmdSetPolygonModeEXT), fan_named(vkCmdSetDepthTestEnable),
    fan_named(vkCmdSetDepthWriteEnable), fan_named(vkCmdSetDepthCompareOp), fan_named(vkCmdSetDepthBoundsTestEnable), fan_named(vkCmdSetCullMode),
    fan_named(vkCmdSetFrontFace), fan_named(vkCmdSetDepthBiasEnable), fan_named(vkCmdSetStencilTestEnable), fan_named(vkCmdSetStencilOp),
    fan_named(vkCmdSetPrimitiveTopology), fan_named(vkCmdSetPrimitiveRestartEnable), fan_named(vkCmdSetAlphaToCoverageEnableEXT),
    fan_named(vkCmdSetRasterizationSamplesEXT), fan_named(vkCmdSetSampleMaskEXT)
  #undef fan_named
  };
  auto it = functions.find(name);
  return it == functions.end() ? nullptr : it->second;
}
PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance, const char*) { return nullptr; }

}

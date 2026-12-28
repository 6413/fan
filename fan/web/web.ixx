module;

#include <fan/utils/utility.h>

#include <webgpu/webgpu.h>
#include <emscripten.h>
#include <emscripten/html5.h>
#include <emscripten/html5_webgpu.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

EM_JS(int, fan_web_parent_width, (const char* sel), { return document.querySelector(UTF8ToString(sel)).parentElement.clientWidth; });
EM_JS(int, fan_web_parent_height, (const char* sel), { return document.querySelector(UTF8ToString(sel)).parentElement.clientHeight; });
// As large on the page as it has pixels: GLFW gives it whole page units, on a zoomed page its picture was then stretched
// by a part of a pixel and everything in it a little soft
// GLFW only hears of the first change of the zoom, its listener asks for the one it started with
EM_JS(void, fan_web_follow_zoom, (), {
  if (GLFW.scale != devicePixelRatio) GLFW.onDevicePixelRatioChange();
});
EM_JS(void, fan_web_fit_canvas, (const char* sel), {
  const canvas = document.querySelector(UTF8ToString(sel));
  canvas.style.setProperty('width', canvas.width / devicePixelRatio + 'px', 'important');
  canvas.style.setProperty('height', canvas.height / devicePixelRatio + 'px', 'important');
});
// Ctrl + wheel is the browser's zoom. GLFW's handler on the canvas takes every wheel, this one comes before it
EM_JS(void, fan_web_leave_zoom, (const char* sel), {
  const canvas = document.querySelector(UTF8ToString(sel));
  for (const name of ['wheel', 'mousewheel']) {
    addEventListener(name, e => { if (e.ctrlKey && e.target == canvas) e.stopPropagation(); }, { capture: true, passive: true });
  }
});

#if defined(FAN_NETWORK)
  extern "C" void fan_web_set_relay(const char* address); // uv_web.cpp
#endif

export module fan.web;

import std;
import fan.print.error;

export import fan.types;
export import fan.types.vector;
export import fan.types.color;
export import fan.graphics.gui.types;
export import fan.graphics.gui.base;
export import fan.web.video;
#if defined(FAN_NETWORK)
  export import fan.event.types;
  export import fan.event;
  export import fan.network;
  export import fan.network.crypto;
#endif
#if defined(FAN_AUDIO_STREAM)
  export import fan.audio.stream;
#endif

export namespace fan::web {
  namespace gui = fan::graphics::gui;

#if defined(FAN_NETWORK)
  // fan.network reaches its server through the relay at the page's own address. For a page that is somewhere else:
  // "wss://host/fan", before the first connection
  void set_relay(const std::string& address) {
    fan_web_set_relay(address.c_str());
  }
#endif

  struct engine_t {
    struct properties_t {
      fan::vec2i window_size = {1280, 720};
      const char* canvas = "#canvas";
    };

    engine_t() : engine_t(properties_t{}) {}
    engine_t(const properties_t& p) : canvas(p.canvas) {
      if (!glfwInit()) {
        fan::throw_error_impl("glfwInit failed");
      }
      glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
      glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
      fan_web_leave_zoom(canvas);
      window = glfwCreateWindow(p.window_size.x, p.window_size.y, "fan", nullptr, nullptr);
      device = emscripten_webgpu_get_device();
      if (!window || !device) {
        fan::throw_error_impl("webgpu device unavailable");
      }
      WGPUSurfaceDescriptorFromCanvasHTMLSelector canvas_desc = {};
      canvas_desc.chain.sType = WGPUSType_SurfaceDescriptorFromCanvasHTMLSelector;
      canvas_desc.selector = canvas;
      WGPUSurfaceDescriptor surface_desc = {};
      surface_desc.nextInChain = &canvas_desc.chain;
      surface = wgpuInstanceCreateSurface(wgpuCreateInstance(nullptr), &surface_desc);
      format = wgpuSurfaceGetPreferredFormat(surface, nullptr);
      queue = wgpuDeviceGetQueue(device);
      gui::init(window, device, format);
      gui::init_fonts();
      resize();
    #if defined(FAN_NETWORK)
      fan::event::init_dispatcher();
    #endif
    }
    ~engine_t() {
      gui::shutdown_graphics_context();
      gui::shutdown_window_context();
      gui::destroy();
      glfwDestroyWindow(window);
      glfwTerminate();
    }

    void loop(std::function<void()> f) {
      frame_cb = std::move(f);
      emscripten_set_main_loop_arg([](void* p) { static_cast<engine_t*>(p)->frame(); }, this, 0, true);
    }
    void frame() {
      f64_t now = glfwGetTime();
      delta_time = now - time;
      time = now;
      glfwPollEvents();
    #if defined(FAN_NETWORK)
      fan::event::process();
    #endif
      resize();
      gui::new_frame();
      frame_cb();
      gui::end_frame();

      WGPURenderPassColorAttachment color = {};
      color.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
      color.loadOp = WGPULoadOp_Clear;
      color.storeOp = WGPUStoreOp_Store;
      color.clearValue = {clear_color.r, clear_color.g, clear_color.b, clear_color.a};
      color.view = wgpuSwapChainGetCurrentTextureView(swap_chain);
      WGPURenderPassDescriptor pass_desc = {};
      pass_desc.colorAttachmentCount = 1;
      pass_desc.colorAttachments = &color;
      WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, nullptr);
      WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &pass_desc);
      gui::render(pass);
      wgpuRenderPassEncoderEnd(pass);
      WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(encoder, nullptr);
      wgpuQueueSubmit(queue, 1, &cmd);
      wgpuCommandBufferRelease(cmd);
      wgpuRenderPassEncoderRelease(pass);
      wgpuCommandEncoderRelease(encoder);
      wgpuTextureViewRelease(color.view);
    }
    void resize() {
      fan::vec2i size(fan_web_parent_width(canvas), fan_web_parent_height(canvas));
      bool changed = size != window_size;
      if (changed) {
        window_size = size;
        glfwSetWindowSize(window, size.x, size.y);
      }
      fan_web_follow_zoom();
      fan::vec2i fb;
      glfwGetFramebufferSize(window, &fb.x, &fb.y);
      if (changed || fb != swap_chain_size) {
        fan_web_fit_canvas(canvas);
      }
      if (fb == swap_chain_size && swap_chain) {
        return;
      }
      swap_chain_size = fb;
      if (swap_chain) {
        wgpuSwapChainRelease(swap_chain);
      }
      WGPUSwapChainDescriptor desc = {};
      desc.usage = WGPUTextureUsage_RenderAttachment;
      desc.format = format;
      desc.width = fb.x;
      desc.height = fb.y;
      desc.presentMode = WGPUPresentMode_Fifo;
      swap_chain = wgpuDeviceCreateSwapChain(device, surface, &desc);
    }

    f64_t& get_delta_time() { return delta_time; }
    fan::vec2 viewport_get_size() const { return fan::vec2(window_size); }
    fan::color& get_clear_color() { return clear_color; }
    void set_window_name(const char* name) { emscripten_set_window_title(name); }
    bool should_close() const { return false; }

    const char* canvas;
    GLFWwindow* window = nullptr;
    WGPUDevice device = nullptr;
    WGPUSurface surface = nullptr;
    WGPUQueue queue = nullptr;
    WGPUSwapChain swap_chain = nullptr;
    WGPUTextureFormat format = WGPUTextureFormat_Undefined;
    fan::vec2i window_size = 0;
    fan::vec2i swap_chain_size = 0;
    fan::color clear_color = fan::color(0.1f, 0.1f, 0.1f, 1.f);
    f64_t time = 0;
    f64_t delta_time = 0;
    std::function<void()> frame_cb;
  };
}

export namespace fan::graphics {
  using engine_t = fan::web::engine_t;
}
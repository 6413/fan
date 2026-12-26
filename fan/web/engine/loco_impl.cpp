module;

#include <fan/utils/utility.h>
#include <cstdint>
#include <coroutine>
#include <emscripten.h>
#include <emscripten/html5.h>
#include <emscripten/html5_webgpu.h>
#include <emscripten/threading.h>
#include <webgpu/webgpu.h>
#ifndef GLFW_INCLUDE_NONE
  #define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

EM_JS(int, fan_web_js_hidden, (), { return document.hidden ? 1 : 0; });
// The canvas drawn through sRGB, as the desktop's window: the gui's colours are linear and are blended as light. A
// canvas has no such format of its own, only a view of it, and emscripten's swap chain can't ask for one
EM_JS(void, fan_web_js_canvas_srgb, (WGPUSwapChain chain, WGPUDevice device), {
  const format = navigator.gpu.getPreferredCanvasFormat();
  WebGPU.mgrSwapChain.get(chain).configure({ device: WebGPU.mgrDevice.get(device), format, viewFormats: [format + '-srgb'], alphaMode: 'opaque',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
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

module fan.graphics.loco;

import fan.event;
import fan.print;
import fan.graphics.gui;
import fan.graphics.gui.types;
import fan.graphics.gui.settings_menu;
import fan.graphics.common_types;

namespace gui = fan::graphics::gui;

global_loco_t& gloco() {
  static global_loco_t loco;
  return loco;
}
static ::gui::settings_menu_t* menu_of(loco_t* l) {
  return (::gui::settings_menu_t*)l->gui.settings_menu;
}

// the canvas, all of it on the page's thread
struct loco_t::page_t {
  WGPUDevice device = nullptr;
  WGPUSurface surface = nullptr;
  WGPUQueue queue = nullptr;
  WGPUSwapChain swap_chain = nullptr;
  WGPUTextureFormat format = WGPUTextureFormat_Undefined;
  fan::vec2i size = 0;

  std::uint32_t done = 0;   // frames shown, the drawing thread waits on it
  std::uint32_t wanted = 0;
  fan::vec2i wanted_size = 0;
  fan::color clear_color;

  void open() {
    device = emscripten_webgpu_get_device();
    WGPUSurfaceDescriptorFromCanvasHTMLSelector canvas = {};
    canvas.chain.sType = WGPUSType_SurfaceDescriptorFromCanvasHTMLSelector;
    canvas.selector = "#canvas";
    WGPUSurfaceDescriptor desc = {};
    desc.nextInChain = &canvas.chain;
    surface = wgpuInstanceCreateSurface(wgpuCreateInstance(nullptr), &desc);
    format = wgpuSurfaceGetPreferredFormat(surface, nullptr);
    queue = wgpuDeviceGetQueue(device);
    fan::graphics::web_open(device);
  }
  void draw() {
    if (!swap_chain || size != wanted_size) {
      size = wanted_size;
      emscripten_set_canvas_element_size("#canvas", size.x, size.y);
      if (swap_chain) {
        wgpuSwapChainRelease(swap_chain);
      }
      WGPUSwapChainDescriptor desc = {};
      desc.usage = WGPUTextureUsage_RenderAttachment;
      desc.format = format;
      desc.width = size.x;
      desc.height = size.y;
      desc.presentMode = WGPUPresentMode_Fifo;
      swap_chain = wgpuDeviceCreateSwapChain(device, surface, &desc);
      fan_web_js_canvas_srgb(swap_chain, device);
    }
    WGPURenderPassColorAttachment color = {};
    color.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    color.loadOp = WGPULoadOp_Clear;
    color.storeOp = WGPUStoreOp_Store;
    color.clearValue = {clear_color.r, clear_color.g, clear_color.b, clear_color.a};
    color.view = fan_web_js_canvas_view(swap_chain);
    WGPURenderPassDescriptor pass_desc = {};
    pass_desc.colorAttachmentCount = 1;
    pass_desc.colorAttachments = &color;
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device, nullptr);
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &pass_desc);
    ::gui::render(pass);
    wgpuRenderPassEncoderEnd(pass);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(queue, 1, &commands);
    fan_web_js_canvas_watch(swap_chain, device);
    wgpuCommandBufferRelease(commands);
    wgpuRenderPassEncoderRelease(pass);
    wgpuCommandEncoderRelease(encoder);
    wgpuTextureViewRelease(color.view);
  }
  void finish(bool drawn) {
    if (done == wanted) {
      return;
    }
    if (drawn) {
      // one frame that failed is skipped. Not answered, the drawing thread waited for it for good
      fan::graphics::page_try("drawing a frame", [](void* p) { ((page_t*)p)->draw(); }, this);
    }
    else {
      ::gui::end_frame();
    }
    __atomic_store_n(&done, wanted, __ATOMIC_RELEASE);
    emscripten_futex_wake(&done, 1);
  }
};

loco_t::loco_t() : loco_t(properties_t()) {}

loco_t::loco_t(const properties_t& p) :
  open_props(p),
  init_gloco([this] { gloco() = this; return true; }()),
  page(std::make_unique<page_t>())
{
  fan::init_manager_t::cleaner();
  fan::event::init_dispatcher();
  fan::graphics::ctx().input_action = &input.input_action;
  gui.settings_menu = new ::gui::settings_menu_t;

  auto& ctx = fan::graphics::ctx();
  ctx.context_functions = &context_functions;
  ctx.render_context = &context;
  ctx.camera_list = &camera_list;
  ctx.shader_list = &shader_list;
  ctx.image_list = &image_list;
  ctx.viewport_list = &viewport_list;
  ctx.window = &window;
  ctx.orthographic_render_view = &orthographic_render_view;
  ctx.perspective_render_view = &perspective_render_view;
  ctx.update_callback = &m_update_callback;
  ctx.lighting = &renderer_state.lighting;
  ctx.console = &gui.console;
  ctx.text_logger = &gui.text_logger;
  ctx.gui_draw_cbs = &gui.gui_draw_cb;
  context_functions = fan::graphics::get_web_context_functions();

  window.open(fan::window_t::properties_t{});
  start_time.start();
  fan::graphics::on_page([&] { page->open(); });

  orthographic_render_view.create_default(window.get_size());
  perspective_render_view.create();
  default_texture = context_functions.create_missing_texture(&context);
  ctx.default_texture = default_texture;
  fan::graphics::icons.play = image_load("icons/play.png");
  fan::graphics::icons.pause = image_load("icons/pause.png");
  fan::graphics::icons.settings = image_load("icons/settings.png");

  fan::graphics::on_page([&] { ::gui::init(window, page->device,
    page->format == WGPUTextureFormat_RGBA8Unorm ? WGPUTextureFormat_RGBA8UnormSrgb : WGPUTextureFormat_BGRA8UnormSrgb); });
  ::gui::init_fonts();
  gui.gui_initialized = true;
  gui.console.open();
  input.init(window);
  menu_of(this)->init_runtime();
}

loco_t::~loco_t() {
  fan::graphics::on_page([] { ::gui::shutdown_graphics_context(); });
  delete menu_of(this);
  gui.settings_menu = nullptr;
}

fan::graphics::context_camera_t& loco_t::camera_get(fan::graphics::camera_nr_t nr) {
  return context_functions.camera_get(&context, nr);
}
void loco_t::camera_set_perspective(fan::graphics::camera_nr_t nr, f32_t fov, const fan::vec2& window_size) {
  context_functions.camera_set_perspective(&context, nr, fov, window_size);
}
void loco_t::viewport_set(fan::graphics::viewport_nr_t nr, const fan::vec2& position, const fan::vec2& size) {
  context_functions.viewport_set_nr(&context, nr, position, size, window.get_size());
}
fan::vec2 loco_t::get_mouse_position() const {
  return fan::graphics::screen_to_world(get_raw_mouse_position(), orthographic_render_view);
}

void loco_t::draw_gui() {
  // the placed pictures, under every window
  auto* back = ::gui::get_background_draw_list();
  for (auto* s : fan::graphics::web_shapes()) {
    if (s->size.x <= 0 || s->size.y <= 0 || !s->image.valid()) {
      continue;
    }
    fan::vec2 middle(s->position.x, s->position.y);
    fan::vec2 from = fan::graphics::world_to_screen(middle - s->size, orthographic_render_view);
    fan::vec2 to = fan::graphics::world_to_screen(middle + s->size, orthographic_render_view);
    back->AddImage((::gui::texture_id_t)fan::graphics::image_get_handle(s->image), from, to, s->tc_position, s->tc_position + s->tc_size);
  }

  for (auto it = gui.gui_draw_cb.GetNodeFirst(); it != gui.gui_draw_cb.dst;) {
    gui.gui_draw_cb.StartSafeNext(it);
    gui.gui_draw_cb[it]();
    it = gui.gui_draw_cb.EndSafeNext();
  }
  if (auto h = ::gui::hud("##text_logger")) {
    gui.text_logger.render();
  }
  auto& actions = input.input_action;
  if (actions.is_clicked(fan::actions::toggle_console)) {
    gui.render_console = !gui.render_console;
    gui.console.force_focus();
  }
  if (gui.render_console) {
    gui.console.render();
  }
  auto* menu = menu_of(this);
  if (!std::exchange(gui.settings_key_used, false) && !::gui::escape_used_by_popup() && !menu->keybind_menu.is_capturing() &&
    actions.is_clicked(fan::actions::toggle_settings) && !menu->keybind_menu.should_suppress_input()) {
    if (gui.render_console) {
      gui.render_console = false;
    }
    else {
      gui.render_settings_menu = !gui.render_settings_menu;
    }
  }
  menu->update();
  if (gui.render_settings_menu) {
    menu->render();
  }

  ++gui.frame_count;
  if (!gui.fps_timer.started()) {
    gui.fps_timer.start_seconds(1.0f);
  }
  if (gui.fps_timer.finished()) {
    gui.last_fps = std::exchange(gui.frame_count, 0);
    gui.fps_timer.restart();
  }
  if (gui.show_fps) {
    ::gui::get_foreground_draw_list()->AddText(fan::vec2(window.get_size().x - 40.f, 4.f), fan::color(0, 1, 0, 1).get_gui_color(),
      std::to_string(gui.last_fps).c_str());
  }
  ::gui::enforce_topmost();
}

void loco_t::show() {
  auto& p = *page;
  p.clear_color = renderer_state.clear_color;
  auto pixels = ::gui::get_io().DisplaySize, scale = ::gui::get_io().DisplayFramebufferScale;
  p.wanted_size = fan::vec2i((int)std::lround(pixels.x * scale.x), (int)std::lround(pixels.y * scale.y));
  std::uint32_t before = p.done;
  p.wanted = before + 1;
  fan::graphics::on_page([&p] {
    emscripten_request_animation_frame([](double, void* d) -> bool {
      ((page_t*)d)->finish(true);
      return false;
    }, &p);
  }, false);
  // a tab that can't be seen gets no frames: they are thrown away there and the program goes on, slower
  while (__atomic_load_n(&p.done, __ATOMIC_ACQUIRE) == before) {
    emscripten_futex_wait(&p.done, before, 100);
    if (__atomic_load_n(&p.done, __ATOMIC_ACQUIRE) == before) {
      fan::graphics::on_page([&p] {
        if (fan_web_js_hidden()) {
          p.finish(false);
        }
      });
    }
  }
}

bool loco_t::process_frame(const std::function<void()>& cb) {
  window.handle_events();
  time = start_time.seconds();
  if (should_close()) {
    return true;
  }
  renderer_state.lighting.update(get_delta_time());

  // makes the fonts' textures when they changed
  fan::graphics::on_page([] { ::gui::new_frame(); });
  ::gui::gizmo::begin_frame();
  ::gui::push_style_color(::gui::col_window_bg, fan::color(0, 0, 0, 0));
  ::gui::push_style_color(::gui::col_docking_empty_bg, fan::color(0, 0, 0, 0));
  ::gui::dock_space_over_viewport(0, ::gui::get_main_viewport());
  if (gui.allow_docking || is_key_down(fan::key_left_control)) {
    ::gui::get_io().ConfigFlags |= ::gui::config_flags_docking_enable;
  }
  else {
    ::gui::get_io().ConfigFlags &= ~::gui::config_flags_docking_enable;
  }
  ::gui::pop_style_color(2);

  ::gui::set_next_window_pos(fan::vec2(0, 0));
  ::gui::set_next_window_size(fan::vec2(window.get_size()));
  int flags = ::gui::window_flags_no_docking | ::gui::window_flags_no_saved_settings | ::gui::window_flags_no_focus_on_appearing |
    ::gui::window_flags_no_move | ::gui::window_flags_no_collapse | ::gui::window_flags_no_background | ::gui::window_flags_no_resize |
    ::gui::dock_node_flags_no_docking_split | ::gui::window_flags_no_title_bar | ::gui::window_flags_no_bring_to_front_on_focus |
    ::gui::window_flags_no_inputs;
  ::gui::begin("##global_renderer", nullptr, flags | (gui.enable_overlay ? 0 : ::gui::window_flags_no_nav | ::gui::window_flags_override_input));

  fan::event::process();
  fan::time::process_tasks();
  for (const auto& f : std::exchange(single_queue, {})) {
    f();
  }
  std::vector<std::coroutine_handle<>> waiting;
  std::swap(waiting, fan::graphics::next_frame_awaiter::get_pending());
  for (const auto& h : waiting) {
    h.resume();
  }
  for (auto it = m_update_callback.GetNodeFirst(); it != m_update_callback.dst;) {
    m_update_callback.StartSafeNext(it);
    m_update_callback[it](this);
    it = m_update_callback.EndSafeNext();
  }

  cb();

  ::gui::end();
  draw_gui();
  show();
  ::gui::set_want_io();
  return false;
}

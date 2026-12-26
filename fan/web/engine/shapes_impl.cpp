module;

#include <fan/utils/utility.h>
#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <webgpu/webgpu.h>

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

module fan.graphics.shapes;

import fan.types.color;
import fan.types.matrix;
import fan.types.compile_time_string;
import fan.math;
import fan.camera;
import fan.window;
import fan.graphics.image_load;
import fan.print.error;

namespace fan::graphics {
  bool page_try(const char* what, void (*f)(void*), void* p) {
    return fan_web_js_try(what, (void*)f, p);
  }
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
    if (wait) {
      emscripten_proxy_sync(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), run, call);
    }
    else {
      emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), run, call);
    }
  }

  static WGPUDevice device = nullptr;
  static WGPUQueue queue = nullptr;

  void* web_device() {
    return device;
  }
  void web_open(void* d) {
    device = (WGPUDevice)d;
    queue = wgpuDeviceGetQueue(device);
  }

  // ---- images ----
  struct web_image_t {
    WGPUTexture texture = nullptr;
    WGPUTextureView view = nullptr;
    bool owned = false;
    bool srgb = false; // the pixels are as they look, turned to linear when read
    fan::vec2ui size = 0;
  };

  static image_data_t& data_of(image_nr_t nr) {
    return (*ctx().image_list)[nr];
  }
  static web_image_t& web_of(image_nr_t nr) {
    return *(web_image_t*)data_of(nr).internal;
  }
  static void release(web_image_t& image) {
    if (image.owned) {
      on_page([view = image.view, texture = image.texture] {
        wgpuTextureViewRelease(view);
        wgpuTextureRelease(texture);
      }, false);
    }
    image = {};
  }
  static image_nr_t new_image() {
    auto nr = ctx().image_list->NewNode();
    auto& data = data_of(nr);
    data.size = 0;
    data.image_path.clear();
    data.image_settings = {};
    data.internal = new web_image_t;
    return nr;
  }

  static std::vector<std::uint8_t> to_rgba(const void* pixels, std::size_t count, int channels, bool bgr) {
    std::vector<std::uint8_t> out(count * 4);
    auto* in = (const std::uint8_t*)pixels;
    for (std::size_t i = 0; i < count; ++i, in += channels) {
      auto* o = &out[i * 4];
      if (channels < 3) {
        // one channel is a mask of white, as the desktop's r8 images in a gui are not used otherwise
        o[0] = o[1] = o[2] = in[0];
        o[3] = channels == 2 ? in[1] : 255;
        continue;
      }
      o[0] = in[bgr ? 2 : 0];
      o[1] = in[1];
      o[2] = in[bgr ? 0 : 2];
      o[3] = channels == 4 ? in[3] : 255;
    }
    return out;
  }

  static void upload(image_nr_t nr, const std::vector<std::uint8_t>& rgba, const fan::vec2ui& size, bool srgb) {
    auto& image = web_of(nr);
    if (!size.x || !size.y) {
      return;
    }
    if (image.size != size || !image.owned || image.srgb != srgb) {
      release(image);
    }
    on_page([&] {
      if (!image.texture) {
        WGPUTextureDescriptor desc = {};
        desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
        desc.dimension = WGPUTextureDimension_2D;
        desc.size = {size.x, size.y, 1};
        desc.format = srgb ? WGPUTextureFormat_RGBA8UnormSrgb : WGPUTextureFormat_RGBA8Unorm;
        desc.mipLevelCount = 1;
        desc.sampleCount = 1;
        image.texture = wgpuDeviceCreateTexture(device, &desc);
        image.view = wgpuTextureCreateView(image.texture, nullptr);
        image.owned = true;
        image.srgb = srgb;
        image.size = size;
      }
      WGPUImageCopyTexture to = {};
      to.texture = image.texture;
      to.aspect = WGPUTextureAspect_All;
      WGPUTextureDataLayout layout = {};
      layout.bytesPerRow = size.x * 4;
      layout.rowsPerImage = size.y;
      WGPUExtent3D extent = {size.x, size.y, 1};
      wgpuQueueWriteTexture(queue, &to, rgba.data(), rgba.size(), &layout, &extent);
    });
    data_of(nr).size = fan::vec2(size.x, size.y);
  }
  static void upload_info(image_nr_t nr, const fan::image::info_t& info, const image_load_properties_t& p) {
    if (!info.data) {
      return;
    }
    int channels = info.channels > 0 ? info.channels : 4;
    data_of(nr).image_settings = p;
    bool bgr = p.format == image_format_e::bgra || p.format == image_format_e::bgr_unorm;
    // as the desktop picks it: a picture with no format asked for is sRGB, a mask is not
    bool srgb = p.format == image_format_e::r8g8b8a8_srgb || (p.format == image_load_properties_defaults::format && channels > 1);
    upload(nr, to_rgba(info.data, (std::size_t)info.size.x * info.size.y, channels, bgr), fan::vec2ui(info.size.x, info.size.y), srgb);
  }
  static image_nr_t load_info(const fan::image::info_t& info, const image_load_properties_t& p) {
    auto nr = new_image();
    upload_info(nr, info, p);
    return nr;
  }
  static image_nr_t load_colors(fan::color* colors, const fan::vec2ui& size, const image_load_properties_t& p) {
    std::vector<std::uint8_t> rgba((std::size_t)size.x * size.y * 4);
    for (std::size_t i = 0; i < rgba.size(); ++i) {
      rgba[i] = (std::uint8_t)std::clamp(colors[i / 4][i % 4] * 255.f + 0.5f, 0.f, 255.f);
    }
    auto nr = new_image();
    data_of(nr).image_settings = p;
    upload(nr, rgba, size, p.format == image_format_e::r8g8b8a8_srgb);
    return nr;
  }
  static image_nr_t missing_texture() {
    return load_info({(void*)fan::image::missing_texture_pixels, fan::vec2i(2, 2), 4, 0}, {});
  }
  static bool reload_path(image_nr_t nr, fan::str_view_t path, const image_load_properties_t& p, const std::source_location& from) {
    auto image = fan::image::load_owned(path, 0, from);
    if (!image.valid()) {
      return false;
    }
    data_of(nr).image_path = std::string(path);
    upload_info(nr, {image.data.get(), fan::vec2i(image.size.x, image.size.y), image.channels, 0}, p);
    return true;
  }
  static image_nr_t load_path(fan::str_view_t path, const image_load_properties_t& p, const std::source_location& from) {
    auto nr = new_image();
    if (!reload_path(nr, path, p, from)) {
      fan::push_memory_log("failed to load image " + std::string(path), fan::log_level_e::error);
      upload_info(nr, {(void*)fan::image::missing_texture_pixels, fan::vec2i(2, 2), 4, 0}, p);
    }
    return nr;
  }

  void web_borrow_view(image_nr_t nr, void* view, const fan::vec2ui& size) {
    auto& image = web_of(nr);
    release(image);
    image.view = (WGPUTextureView)view;
    image.size = size;
    data_of(nr).size = fan::vec2(size.x, size.y);
  }

  // ---- cameras and viewports: the desktop's (fan.graphics.vulkan.core) without the card's part ----
  static context_camera_t& camera(camera_nr_t nr) {
    return (*ctx().camera_list)[nr];
  }
  static context_viewport_t& viewport(viewport_nr_t nr) {
    return (*ctx().viewport_list)[nr];
  }
  static void camera_update(camera_nr_t nr) {
    auto& c = camera(nr);
    c.projection = fan::math::ortho<fan::mat4>(c.coordinates.left / c.zoom, c.coordinates.right / c.zoom,
      c.coordinates.top / c.zoom, c.coordinates.bottom / c.zoom, 0.f, c.zfar);
    c.view[3][0] = 0;
    c.view[3][1] = 0;
    c.view[3][2] = 0;
    c.view = c.view.translate(c.position);
    fan::vec3 position = c.view.get_translation();
    c.view = fan::math::look_at_right<fan::mat4, fan::vec3>(position, position + c.front, fan::camera::world_up);
  }
  static void camera_ortho(camera_nr_t nr, fan::vec2 x, fan::vec2 y) {
    camera(nr).coordinates.v = fan::vec4(x, y);
    camera_update(nr);
  }
  static fan::vec2 camera_middle(const context_camera_t& c) {
    return fan::vec2(c.coordinates.left + c.coordinates.right, c.coordinates.top + c.coordinates.bottom) / (2.f * c.zoom);
  }

  context_functions_t get_web_context_functions() {
    context_functions_t f {};
    f.image_create = [](void*) { return new_image(); };
    f.image_get_handle = [](void*, image_nr_t nr) -> std::uint64_t { return (std::uintptr_t)web_of(nr).view; };
    f.image_get = [](void*, image_nr_t nr) -> void* { return data_of(nr).internal; };
    f.image_erase = [](void*, image_nr_t nr) {
      release(web_of(nr));
      delete (web_image_t*)data_of(nr).internal;
      ctx().image_list->Recycle(nr);
    };
    f.image_unload = f.image_erase;
    f.image_bind = [](void*, image_nr_t) {};
    f.image_bind_unit = [](void*, image_nr_t, std::uint32_t) {};
    f.image_bind_params = [](void*, image_nr_t, std::uint32_t, std::uint32_t, std::uint32_t) {};
    f.image_unbind = [](void*, image_nr_t) {};
    f.image_get_settings = [](void*, image_nr_t nr) -> image_load_properties_t& { return data_of(nr).image_settings; };
    f.image_set_settings = [](void*, image_nr_t nr, const image_load_properties_t& p) { data_of(nr).image_settings = p; };
    f.image_load_info = [](void*, const fan::image::info_t& info) { return load_info(info, {}); };
    f.image_load_info_props = [](void*, const fan::image::info_t& info, const image_load_properties_t& p) { return load_info(info, p); };
    f.request_image_load_async = [](void*, fan::str_view_t path, const image_load_properties_t& p,
      std::function<void(const decoded_image_payload_t&)> done) {
      auto nr = load_path(path, p, std::source_location::current());
      if (done) {
        decoded_image_payload_t payload {};
        payload.filename = std::string(path);
        payload.size = fan::vec2ui(data_of(nr).size.x, data_of(nr).size.y);
        payload.channels = 4;
        payload.properties = p;
        payload.target_nr = nr;
        done(payload);
      }
      return nr;
    };
    f.process_async_image_uploads = [](void*) {};
    f.image_load_path = [](void*, fan::str_view_t path, const std::source_location& from) { return load_path(path, {}, from); };
    f.image_load_path_props = [](void*, fan::str_view_t path, const image_load_properties_t& p, const std::source_location& from) {
      return load_path(path, p, from);
    };
    f.image_load_colors = [](void*, fan::color* colors, const fan::vec2ui& size) { return load_colors(colors, size, {}); };
    f.image_load_colors_props = [](void*, fan::color* colors, const fan::vec2ui& size, const image_load_properties_t& p) {
      return load_colors(colors, size, p);
    };
    f.create_missing_texture = [](void*) { return missing_texture(); };
    f.create_transparent_texture = [](void*) {
      return load_info({(void*)fan::image::transparent_texture_pixels, fan::vec2i(2, 2), 4, 0}, {});
    };
    f.image_reload_image_info = [](void*, image_nr_t nr, const fan::image::info_t& info) { upload_info(nr, info, data_of(nr).image_settings); };
    f.image_reload_image_info_props = [](void*, image_nr_t nr, const fan::image::info_t& info, const image_load_properties_t& p) {
      upload_info(nr, info, p);
    };
    f.image_reload_path = [](void*, image_nr_t nr, fan::str_view_t path, const std::source_location& from) {
      reload_path(nr, path, data_of(nr).image_settings, from);
    };
    f.image_reload_path_props = [](void*, image_nr_t nr, fan::str_view_t path, const image_load_properties_t& p, const std::source_location& from) {
      reload_path(nr, path, p, from);
    };
    f.image_get_pixel_data = [](void*, image_nr_t, std::uint32_t, fan::vec2, fan::vec2) { return std::vector<std::uint8_t>(); };
    f.image_read_pixels = [](void*, image_nr_t, fan::vec2, fan::vec2) { return std::vector<std::uint8_t>(); };
    f.image_create_color = [](void*, const fan::color& color) {
      fan::color c = color;
      return load_colors(&c, fan::vec2ui(1, 1), {});
    };
    f.image_create_color_props = [](void*, const fan::color& color, const image_load_properties_t& p) {
      fan::color c = color;
      return load_colors(&c, fan::vec2ui(1, 1), p);
    };
    f.image_create_data = [](void*, void* data, const fan::vec2ui& size, const image_load_properties_t& p) {
      return load_info({data, fan::vec2i(size.x, size.y), (int)get_channel_amount(p.format), 0}, p);
    };

    f.camera_create = [](void*) { return ctx().camera_list->NewNode(); };
    f.camera_get = [](void*, camera_nr_t nr) -> context_camera_t& { return camera(nr); };
    f.camera_erase = [](void*, camera_nr_t nr) { ctx().camera_list->Recycle(nr); };
    f.camera_create_params = [](void*, const fan::vec2& x, const fan::vec2& y) {
      auto nr = ctx().camera_list->NewNode();
      camera_ortho(nr, x, y);
      return nr;
    };
    f.camera_get_position = [](void*, camera_nr_t nr) { return camera(nr).position; };
    f.camera_set_position = [](void*, camera_nr_t nr, const fan::vec3& p) {
      camera(nr).position = p;
      camera_update(nr);
    };
    f.camera_get_center = [](void*, camera_nr_t nr) -> fan::vec3 {
      auto& c = camera(nr);
      return fan::vec2(c.position.x, c.position.y) + camera_middle(c);
    };
    f.camera_set_center = [](void*, camera_nr_t nr, const fan::vec3& p) {
      auto& c = camera(nr);
      c.position = fan::vec3(fan::vec2(p.x, p.y) - camera_middle(c), p.z);
      camera_update(nr);
    };
    f.camera_get_size = [](void*, camera_nr_t nr) {
      auto& c = camera(nr).coordinates;
      return fan::vec2(std::abs(c.right - c.left), std::abs(c.bottom - c.top));
    };
    f.camera_get_zoom = [](void*, camera_nr_t nr) { return camera(nr).zoom; };
    f.camera_set_zoom = [](void*, camera_nr_t nr, f32_t zoom) {
      camera(nr).zoom = zoom;
      camera_update(nr);
    };
    f.camera_set_ortho = [](void*, camera_nr_t nr, fan::vec2 x, fan::vec2 y) { camera_ortho(nr, x, y); };
    f.camera_set_perspective = [](void*, camera_nr_t nr, f32_t fov, const fan::vec2& size) {
      auto& c = camera(nr);
      c.fov = fov;
      c.projection = fan::math::perspective<fan::mat4>(fan::math::radians(fov), size.x / size.y, c.znear, c.zfar);
      c.update_view();
      c.view = c.get_view_matrix();
    };
    f.camera_rotate = [](void*, camera_nr_t nr, const fan::vec2& offset) {
      camera(nr).rotate_camera(offset);
      camera(nr).view = camera(nr).get_view_matrix();
    };

    f.viewport_create = [](void*) {
      auto nr = ctx().viewport_list->NewNode();
      viewport(nr) = {0, 1};
      return nr;
    };
    f.viewport_create_params = [](void*, const fan::vec2& position, const fan::vec2& size, const fan::vec2&) {
      auto nr = ctx().viewport_list->NewNode();
      viewport(nr) = {position, size};
      return nr;
    };
    f.viewport_get = [](void*, viewport_nr_t nr) -> context_viewport_t& { return viewport(nr); };
    f.viewport_erase = [](void*, viewport_nr_t nr) { ctx().viewport_list->Recycle(nr); };
    f.viewport_get_position = [](void*, viewport_nr_t nr) { return viewport(nr).position; };
    f.viewport_get_size = [](void*, viewport_nr_t nr) { return viewport(nr).size; };
    f.viewport_set = [](void*, const fan::vec2&, const fan::vec2&, const fan::vec2&) {};
    f.viewport_set_nr = [](void*, viewport_nr_t nr, const fan::vec2& position, const fan::vec2& size, const fan::vec2&) {
      viewport(nr) = {position, size};
    };
    f.viewport_zero = [](void*, viewport_nr_t nr) { viewport(nr) = {0, 0}; };
    f.viewport_inside = [](void*, viewport_nr_t nr, const fan::vec2& p) {
      auto& v = viewport(nr);
      return p.x >= v.position.x && p.y >= v.position.y && p.x < v.position.x + v.size.x && p.y < v.position.y + v.size.y;
    };
    f.viewport_inside_wir = f.viewport_inside;
    return f;
  }

  // ---- shapes ----
  static std::vector<shape_t*>& all_shapes() {
    static std::vector<shape_t*> all;
    return all;
  }
  shapes::shape_t::shape_t() : image(image_t::invalid()), own(image_t::invalid()) {
    all_shapes().push_back(this);
  }
  shapes::shape_t::shape_t(const shape_t& o) : shape_t() {
    *this = o;
  }
  shapes::shape_t& shapes::shape_t::operator=(const shape_t& o) {
    image = o.image;
    position = o.position;
    size = o.size;
    tc_position = o.tc_position;
    tc_size = o.tc_size;
    placed = o.placed;
    return *this;
  }
  shapes::shape_t::~shape_t() {
    std::erase(all_shapes(), this);
  }
  std::vector<shape_t*> web_shapes() {
    std::vector<shape_t*> placed;
    std::copy_if(all_shapes().begin(), all_shapes().end(), std::back_inserter(placed), [](auto* s) { return s->placed; });
    std::stable_sort(placed.begin(), placed.end(), [](auto* a, auto* b) { return a->position.z < b->position.z; });
    return placed;
  }

  void shapes::shape_t::reload(std::uint8_t format, void** data, const fan::vec2& image_size) {
    fan::vec2ui s(image_size.x, image_size.y);
    std::vector<std::uint8_t> rgba((std::size_t)s.x * s.y * 4);
    auto* y = (const std::uint8_t*)data[0];
    if (!y || rgba.empty()) {
      return;
    }
    bool nv12 = format == image_format_e::nv12, planar = format == image_format_e::yuv420p, full = format == image_format_e::yuv444p;
    if (nv12 || planar || full) {
      auto* u = (const std::uint8_t*)data[1];
      auto* v = (const std::uint8_t*)data[2];
      auto byte = [](f32_t f) { return (std::uint8_t)std::clamp(f, 0.f, 255.f); };
      for (std::uint32_t r = 0; r < s.y; ++r) {
        for (std::uint32_t c = 0; c < s.x; ++c) {
          std::size_t at = nv12 ? (std::size_t)(r / 2) * s.x + (c & ~1u) : full ? (std::size_t)r * s.x + c : (std::size_t)(r / 2) * (s.x / 2) + c / 2;
          f32_t l = 1.164f * (y[(std::size_t)r * s.x + c] - 16), cb = u[at] - 128.f, cr = (nv12 ? u[at + 1] : v[at]) - 128.f;
          auto* o = &rgba[((std::size_t)r * s.x + c) * 4];
          o[0] = byte(l + 1.793f * cr);
          o[1] = byte(l - 0.213f * cb - 0.533f * cr);
          o[2] = byte(l + 2.112f * cb);
          o[3] = 255;
        }
      }
    }
    else {
      rgba = to_rgba(y, (std::size_t)s.x * s.y, 4, format == image_format_e::bgra);
    }
    if (!own.valid()) {
      own = new_image();
    }
    upload(own, rgba, s, true);
    image = own;
  }
}

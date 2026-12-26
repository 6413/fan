module;

#include <cstdint>

// fan.graphics.shapes for the browser: pictures placed in the window (a stream's), and the page's graphics card
// (WebGPU) behind fan's images. The gui draws everything else
export module fan.graphics.shapes;

import std;
import fan.types;
import fan.types.vector;
import fan.graphics.common_context;

export namespace fan::graphics {
  // the browser's objects are on the page's thread: f runs there. wait: until it has
  void on_page(std::function<void()> f, bool wait = true);
  // f(p) on the page's thread, false when it threw (noted for the debug panel, the page goes on)
  bool page_try(const char* what, void (*f)(void*), void* p);

  void* web_device();
  void web_open(void* device);
  context_functions_t get_web_context_functions();
  // an image made elsewhere (a decoded video picture): the view stays its owner's
  void web_borrow_view(image_nr_t nr, void* view, const fan::vec2ui& size);
  inline std::uint64_t image_get_handle(image_nr_t nr) {
    return ctx()->image_get_handle(ctx(), nr);
  }

  // what the desktop's backends keep here
  struct context_t {};

  struct shapes {
    struct shape_t {
      shape_t();
      shape_t(const shape_t& o);
      shape_t& operator=(const shape_t& o);
      ~shape_t();

      image_t get_image() const { return image; }
      void set_image(const image_t& i) { image = i; }
      fan::vec3 get_position() const { return position; }
      void set_position(const fan::vec3& p) { position = p; }
      void set_position(const fan::vec2& p) {
        position.x = p.x;
        position.y = p.y;
      }
      fan::vec2 get_size() const { return size; }
      void set_size(const fan::vec2& s) { size = s; }
      fan::vec2 get_tc_size() const { return tc_size; }
      void set_tc_size(const fan::vec2& s) { tc_size = s; }
      fan::vec2 get_tc_position() const { return tc_position; }
      void set_tc_position(const fan::vec2& p) { tc_position = p; }
      // the further pictures a shader of the desktop's could use
      std::array<image_t, 30> get_images() const { return {}; }
      void set_images(const std::array<image_t, 30>&) {}
      // planes of a picture that isn't on the graphics card yet
      void reload(std::uint8_t format, void** data, const fan::vec2& image_size);

      image_t image;
      image_t own; // made by reload
      fan::vec3 position = 0;
      fan::vec2 size = 0;
      fan::vec2 tc_position = 0;
      fan::vec2 tc_size = 1;
      bool placed = false; // made with properties: drawn
    };
  };
  using shape_t = shapes::shape_t;

  // every placed shape, the lowest first
  std::vector<shape_t*> web_shapes();
}

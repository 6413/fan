// fan.graphics for the browser: the pictures a program places in its window
export module fan.graphics;

import std;
import fan.types;
import fan.types.vector;
export import fan.graphics.common_context;
export import fan.graphics.common_types;
export import fan.graphics.shapes;

export namespace fan::graphics {
  struct universal_image_renderer_properties_t {
    render_view_t* render_view = nullptr;
    fan::vec3 position = 0;
    fan::vec2 size = 0;
    fan::vec2 tc_position = 0;
    fan::vec2 tc_size = 1;
    image_t image = get_default_texture();
  };
  struct universal_image_renderer_t : shapes::shape_t {
    universal_image_renderer_t() = default;
    universal_image_renderer_t(const universal_image_renderer_properties_t& p) {
      position = p.position;
      size = p.size;
      tc_size = p.tc_size;
      image = p.image;
      placed = true;
    }
  };
}

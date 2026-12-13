module;

#if defined (FAN_WINDOW)

#include <coroutine>
#define POSITION2_WINDOW_CENTER fan::vec2(fan::graphics::ctx().window->get_size() / 2.f)
#define POSITION3_WINDOW_CENTER fan::vec3(POSITION2_WINDOW_CENTER, 0)

#include <fan/utils/utility.h>

#endif

export module fan.graphics;

#if defined (FAN_WINDOW)

import std;

import fan.print;

import fan.types;
import fan.types.color;
import fan.types.compile_time_string;

#if defined(FAN_JSON)
  import fan.types.json;
#endif

import fan.graphics.common_context;
export import fan.graphics.common_types;
export import fan.graphics.material;
import fan.graphics.shapes.types;
import fan.graphics.shapes;
import fan.pathfind;
import fan.graphics.image_load;

import fan.time;

import fan.window.input;
import fan.window.input_action;
import fan.window;

import fan.texture_pack.tp0;

import fan.event.types;
import fan.event;
import fan.math;

import fan.random;
import fan.physics.types;

import fan.ecs;

import fan.print.error;

export namespace fan::ecs {
  struct c_rectangle { fan::vec2 size; fan::color color; f32_t depth = 0.f; };
  struct c_line { fan::vec2 offset; fan::color color; f32_t thickness = 1.f; f32_t depth = 0.f; };
  struct c_rectangle_bordered {
    fan::vec2 size;
    fan::color outer_col;
    fan::vec2 inner_size;
    fan::color inner_col;
  };
}

export namespace fan::graphics {
  extern fan::graphics::image_t invalid_image;
  fan::graphics::render_view_t add_render_view();
  fan::graphics::render_view_t add_render_view(const fan::vec2& ortho_x, const fan::vec2& ortho_y, const fan::vec2& viewport_position, const fan::vec2& viewport_size);
}

export namespace fan::graphics {

#if defined(FAN_2D)
  fan::graphics::context_image_t image_get(fan::graphics::image_nr_t nr);
  std::vector<std::uint8_t> image_get_pixel_data(fan::graphics::image_nr_t nr, int image_format, fan::vec2 uvp = 0, fan::vec2 uvs = 1);

  fan::graphics::shader_nr_t shader_get_nr(std::uint16_t shape_type);
  fan::graphics::shader_list_t::nd_t& shader_get_data(std::uint16_t shape_type);
  bool shader_update_fragment(std::uint16_t shape_type, const std::string_view fragment_file_path, const std::string& fragment);

  using sprite_flags_e = fan::graphics::sprite_flags_e;

  struct light_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = fan::vec3(0, 0, 0);
    fan::vec2 parallax_factor = 0;
    fan::vec2 size = 128.f;
    fan::vec2 rotation_point = fan::vec2(0, 0);
    fan::color color = fan::color(1, 1, 1, 1);
    fan::vec3 rotation_vector = fan::vec3(0, 0, 1);
    std::uint32_t flags = 0;
    fan::vec3 angle = fan::vec3(0, 0, 0);
    bool enable_culling = true;
  };

  struct light_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    light_t() = default;
    light_t(light_properties_t p);
    light_t(const fan::vec3& position, const fan::vec2& size, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    // auto to support physics bodies
    template <fan::is_not_vector T>
    light_t(T& parent, const fan::vec2& size, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view) : 
      light_t(light_properties_t {
        .render_view = render_view,
        .position = parent.get_position(),
        .size = size,
        .color = color
      }) { parent.add_child(*this); }
  };

  struct line_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 src = POSITION3_WINDOW_CENTER;
    fan::vec2 dst = fan::vec2(1, 1);
    fan::color color = fan::color(1, 1, 1, 1);
    f32_t thickness = 4.0f;
    bool blending = true;
    std::uint8_t draw_mode = fan::graphics::primitive_topology_t::triangles;
    bool enable_culling = true;
  };

  struct line_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    line_t() = default;
    line_t(line_properties_t p);
    line_t(const fan::vec3& src, const fan::vec3& dst, const fan::color& color = fan::colors::white, f32_t thickness = 3.f, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  };

  struct rectangle_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 size = fan::vec2(32, 32);
    fan::color color = fan::color(1, 1, 1, 1);
    fan::color outline_color = color;
    fan::vec3 angle = 0;
    fan::vec2 rotation_point = 0;
    bool blending = true;
    bool enable_culling = true;
  };

  struct rectangle_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    rectangle_t() = default;
    rectangle_t(rectangle_properties_t p);
    rectangle_t(const fan::vec3& position, const fan::vec2& size, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  };

  struct sprite_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 size = fan::vec2(32, 32);
    fan::vec3 angle = 0;
    fan::color color = fan::color(1, 1, 1, 1);
    fan::vec2 rotation_point = 0;
    fan::graphics::image_t image{fan::graphics::ctx().default_texture};
    fan::vec2 tc_position = 0;
    fan::vec2 tc_size = 1;
    std::array<fan::graphics::image_t, 30> images;
    fan::vec2 parallax_factor = 0;
    bool blending = true;
    std::uint32_t flags = sprite_flags_e::circle | sprite_flags_e::multiplicative;
    fan::graphics::texture_pack::unique_t texture_pack_unique_id;
    bool enable_culling = true;
  };

  struct sprite_t : fan::graphics::shapes::shape_t {
    ////using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    sprite_t(const fan::graphics::shapes::shape_t& s) : fan::graphics::shapes::shape_t(s) {}
    sprite_t(fan::graphics::shapes::shape_t&& s) : fan::graphics::shapes::shape_t(std::move(s)) {}
  #if defined (FAN_JSON)
    //sprite_t(const fan::json&) = delete;
  #endif

    sprite_t() = default;
    sprite_t(sprite_properties_t p);
    sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::graphics::image_t& image, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::graphics::sprite_sheet_t& sprite_sheet, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    sprite_t(const fan::vec3& position, const fan::vec2& size,  fan::vec3 angle, const fan::graphics::image_t& image, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    sprite_t(const fan::graphics::image_t& image, const fan::vec3& position = POSITION3_WINDOW_CENTER, const fan::vec2& size = POSITION2_WINDOW_CENTER);
    // for single color texture
    sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::color& single_color);
    sprite_t(const fan::vec3& position, const fan::vec2& size, std::initializer_list<fan::color> colors, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    sprite_t(const fan::vec3& position, const fan::vec2& size, const std::vector<std::uint8_t>& data, const fan::vec2ui& tex_size, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view, int channels = 4);
    template <std::size_t N>
    sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::color(&colors)[N], render_view_t* render_view = fan::graphics::ctx().orthographic_render_view)
      : sprite_t(sprite_properties_t {
        .render_view = render_view,
        .position = position,
        .size = size,
        .image = fan::graphics::image_load(std::span<const fan::color>(colors, N), fan::vec2ui(N, 1))
      }) {}
    sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::graphics::image_t& image, const fan::graphics::image_load_properties_t& p, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);

    sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::image::info_t& info, const fan::graphics::image_load_properties_t& p = image_presets::pixel_art(), render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  };

  struct unlit_sprite_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 size = fan::vec2(32, 32);
    fan::vec3 angle = 0;
    fan::color color = fan::color(1, 1, 1, 1);
    fan::vec2 rotation_point = 0;
    fan::graphics::image_t image{fan::graphics::ctx().default_texture};
    std::array<fan::graphics::image_t, 30> images;
    fan::vec2 tc_position = 0;
    fan::vec2 tc_size = 1;
    bool blending = true;
    bool enable_culling = true;
  };

  struct unlit_sprite_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    unlit_sprite_t() = default;
    unlit_sprite_t(unlit_sprite_properties_t p);
    unlit_sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::graphics::image_t& image, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    unlit_sprite_t(const fan::vec3& position, const fan::vec2& size, std::initializer_list<fan::color> colors, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    unlit_sprite_t(const fan::vec3& position, const fan::vec2& size, const std::vector<std::uint8_t>& data, const fan::vec2ui& tex_size, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view, int channels = 4);
    template <std::size_t N>
    unlit_sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::color(&colors)[N], render_view_t* render_view = fan::graphics::ctx().orthographic_render_view)
      : unlit_sprite_t(unlit_sprite_properties_t {
          .render_view = render_view,
          .position = position,
          .size = size,
          .image = fan::graphics::image_load(std::span<const fan::color>(colors, N), fan::vec2ui(N, 1))
        }) {}
    unlit_sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::graphics::image_t& image, const fan::graphics::image_load_properties_t& p, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    unlit_sprite_t(const fan::vec3& position, const fan::vec2& size, const fan::image::info_t& info, const fan::graphics::image_load_properties_t& p = image_presets::pixel_art(), render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  };

  struct circle_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    f32_t radius = 32.f;
    fan::color color = fan::color(1, 1, 1, 1);
    fan::color outline_color = color;
    f32_t outline_width = 2.f;
    fan::vec3 angle = 0;
    bool blending = true;
    std::uint32_t flags = 0;
    bool enable_culling = true;
  };

  struct circle_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    circle_t() = default;
    circle_t(circle_properties_t p);
    circle_t(const fan::vec3& position, f32_t radius = circle_properties_t{}.radius, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  };

  struct capsule_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 center0 = 0;
    fan::vec2 center1 {0.f, 128.f};
    f32_t radius = 64.0f;
    fan::vec3 angle = 0.f;
    fan::color color = fan::color(1, 1, 1, 1);
    fan::color outline_color = color;
    bool blending = true;
    std::uint32_t flags = 0;
    bool enable_culling = true;
  };

  struct capsule_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    capsule_t() = default;
    capsule_t(capsule_properties_t p);
    capsule_t(fan::vec3 position, fan::vec2 center0, fan::vec2 center1, f32_t radius, fan::color color);
  };

  struct polygon_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = fan::vec3(0, 0, 0);
    std::vector<vertex_t> vertices;
    fan::vec3 angle = 0;
    fan::vec2 rotation_point = 0;
    bool blending = true;
    std::uint8_t draw_mode = fan::graphics::primitive_topology_t::triangle_strip;
    std::uint32_t vertex_count = 3;
    bool enable_culling = true;
  };

  struct polygon_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    polygon_t() = default;
    polygon_t(polygon_properties_t p);
    void update_vertices(const std::vector<fan::graphics::vertex_t>& verts);
  };

  // vertex builders for polygon_t with draw_mode = primitive_topology_t::triangles, in local space
  // fills a star-shaped outline with triangles from 'center', center_color fading to rim_color
  std::vector<vertex_t> polygon_fill(const std::vector<fan::vec2>& outline, const fan::color& center_color, const fan::color& rim_color, const fan::vec2& center = fan::vec2(0, 0));
  // triangles between two closed outlines with the same point count, e.g. a ring
  std::vector<vertex_t> polygon_band(const std::vector<fan::vec2>& inner, const std::vector<fan::vec2>& outer, const fan::color& inner_color, const fan::color& outer_color);
  // the same angles as 'outline', moved to distance 'radius' from the origin (for bands)
  std::vector<fan::vec2> outline_at_radius(const std::vector<fan::vec2>& outline, f32_t radius);
  // closed circle outline
  std::vector<fan::vec2> circle_outline(f32_t radius, int segments = 64);
  // spur gear outline (fan::math::gear_tooth): teeth centered on angles 2*pi*i/teeth, pitch radius
  // module*teeth/2. gears that mesh share a module. internal teeth point toward the center
  std::vector<fan::vec2> gear_outline(int teeth, f32_t module, bool internal = false);
  // appends one triangle, a color per corner
  void append_triangle(std::vector<vertex_t>& v, const fan::vec2& a, const fan::vec2& b, const fan::vec2& c, const fan::color& ca, const fan::color& cb, const fan::color& cc);
  // appends a filled circle around 'center'
  void append_disk(std::vector<vertex_t>& v, const fan::vec2& center, f32_t radius, const fan::color& color, int segments = 16);
  // appends a ring sector between radii r0 and r1 from angle a0 to a1 (radians), e.g. spokes cut out of a wheel
  void append_ring_sector(std::vector<vertex_t>& v, f32_t r0, f32_t r1, f32_t a0, f32_t a1, const fan::color& color, int segments = 8);
  // a polygon_t drawing a triangle list (from the builders above) at 'position'
  polygon_t triangles_polygon(const std::vector<vertex_t>& vertices, const fan::vec3& position);

  // a spur gear shape. Gears that mesh share a module (tooth size); mesh_with puts one next to another with its
  // teeth in the other's gaps, then drive(angle) on every gear of a train turns them all together:
  //   fan::graphics::gear_t a{{ .position = fan::vec3(400, 300, 0), .teeth = 20 }}, b{{ .teeth = 12 }};
  //   b.mesh_with(a, 0.f);              // to the right of a
  //   loop: t += dt; a.drive(t); b.drive(t);
  struct gear_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = fan::vec3(0, 0, 0);
    int teeth = 16;
    f32_t module = 8.f; // pitch radius = module * teeth / 2
    fan::color color = fan::color(0.85f, 0.65f, 0.3f, 1.f);
    f32_t angle = 0;
    bool details = true; // spokes or holes and a hub cap, drawn at position.z + 1
    // a picture to draw instead of the flat colored teeth (turns with the gear): the gear centered in it, the
    // image's half width covering image_radius world units (0: the tip radius). Unlit, or lit by
    // set_material_lighting when normal_map and material_map are given too (see sprite_flags_e::material)
    const fan::graphics::image_t* image = nullptr;
    const fan::graphics::image_t* normal_map = nullptr;
    const fan::graphics::image_t* material_map = nullptr;
    f32_t image_radius = 0;
    // with an image: a shadow of the picture cast this far (world units, away from the light) at position.z - 50
    fan::vec2 shadow_offset = fan::vec2(0, 0);
    f32_t shadow_alpha = 0.55f;
    // with a lit image: the gear is this thick, its side showing below its face (as from a camera tilted a little
    // toward the top of the screen), drawn at position.z - 1 and - 2
    f32_t thickness = 0;
  };
  // lighting for sprites drawn with flags = sprite_flags_e::material: color in image, a normal map in images[1]
  // (normal * 0.5 + 0.5, x along the image's width, y down it, z out of it) and a material map in images[2]
  // (r specular strength, g gloss, b ambient occlusion, a metalness). Positions are in world units, position.z
  // is a light's height above the picture. Call each frame the camera or the lights move; up to 8 lights.
  struct material_light_t {
    fan::vec3 position = fan::vec3(0, 0, 300);
    f32_t radius = 600.f; // fades out by this distance across the picture
    fan::color color = fan::color(1, 1, 1, 1); // rgb * a
  };
  void set_material_lighting(const fan::color& ambient, const fan::vec3& key_direction, const fan::color& key_color,
    const std::vector<material_light_t>& lights, const render_view_t& render_view = *fan::graphics::ctx().orthographic_render_view);
  // a second directional light for those sprites, usually low and from behind, so it catches edges and bevels (a rim
  // light). Off until set; color alpha scales it
  void set_material_rim_light(const fan::vec3& direction, const fan::color& color);

  struct gear_t {
    int teeth = 0;
    f32_t module = 0;
    f32_t speed = 1, phase = 0; // drive(t) sets angle = speed * t + phase
    fan::graphics::shapes::shape_t body, detail, shadow, shadow_soft, side[2];
    fan::vec2 shadow_offset = fan::vec2(0, 0), side_offset = fan::vec2(0, 0);

    gear_t() = default;
    gear_t(const gear_properties_t& p);
    f32_t pitch_radius() const { return module * teeth * 0.5f; }
    f32_t tip_radius() const { return pitch_radius() + module; }
    fan::vec3 get_position() const { return body.get_position(); }
    fan::vec2 center() const { fan::vec3 p = get_position(); return fan::vec2(p.x, p.y); }
    f32_t angle_at(f32_t t) const { return std::fmod(speed * t + phase, fan::math::two_pi); }
    // move and turn the teeth and the details together
    void set_position(const fan::vec3& position);
    void set_angle(f32_t angle);
    // moves this gear next to 'driver', 'direction' radians from the driver's center, meshing with it:
    // it turns the other way, driver.teeth / teeth times as fast
    void mesh_with(const gear_t& driver, f32_t direction);
    void drive(f32_t t);
  };

  struct grid_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = fan::vec3(0, 0, 0);
    fan::vec2 size = 128.f;
    fan::vec2 grid_size = fan::vec2(32);
    fan::vec2 rotation_point = fan::vec2(0, 0);
    fan::color color = fan::color(1, 1, 1, 1);
    fan::vec3 angle = fan::vec3(0, 0, 0);
    bool enable_culling = true;
  };

  struct grid_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    grid_t() = default;
    grid_t(grid_properties_t p);
  };

  struct universal_image_renderer_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 size = 32;
    fan::vec2 tc_position = 0;
    fan::vec2 tc_size = 1;
    bool blending = true;
    std::array<fan::graphics::image_t, 4> images = {
      fan::graphics::image_t{fan::graphics::ctx().default_texture},
      fan::graphics::image_t{fan::graphics::ctx().default_texture},
      fan::graphics::image_t{fan::graphics::ctx().default_texture},
      fan::graphics::image_t{fan::graphics::ctx().default_texture}
    };
    std::uint8_t draw_mode = fan::graphics::primitive_topology_t::triangles;
    bool enable_culling = true;
  };

  struct universal_image_renderer_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    universal_image_renderer_t() = default;
    universal_image_renderer_t(const universal_image_renderer_properties_t& p);
  };

  struct gradient_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 size = POSITION2_WINDOW_CENTER;
    std::array<fan::color, 4> color = {
      fan::random::color(),
      fan::random::color(),
      fan::random::color(),
      fan::random::color()
    };
    bool blending = true;
    fan::vec3 angle = 0;
    fan::vec2 rotation_point = 0;
    std::uint8_t draw_mode = fan::graphics::primitive_topology_t::triangles;
    bool enable_culling = true;
  };

  struct gradient_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    gradient_t() = default;
    gradient_t(const gradient_properties_t& p);
    gradient_t(fan::vec3 position, fan::vec2 size, std::array<fan::color, 4> color);
    gradient_t(
      const fan::color& top, 
      const fan::color& bottom,
      const fan::vec3& position = POSITION3_WINDOW_CENTER,
      const fan::vec2& size = POSITION2_WINDOW_CENTER
    );
  };

  struct shader_shape_properties_t {
    render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = POSITION3_WINDOW_CENTER;
    fan::vec2 size = POSITION2_WINDOW_CENTER;
    fan::vec2 rotation_point = 0;
    fan::color color = fan::colors::white;
    fan::vec3 angle = fan::vec3(0);
    std::uint32_t flags = 0;
    fan::vec2 tc_position = 0;
    fan::vec2 tc_size = 1;
    fan::graphics::shader_t shader;
    fan::graphics::image_t image{fan::graphics::ctx().default_texture};
    std::array<fan::graphics::image_t, 30> images;
    std::uint8_t draw_mode = fan::graphics::primitive_topology_t::triangles;
    bool blending = true;
    bool enable_culling = true;
  };

  struct shader_shape_t : fan::graphics::shapes::shape_t {
    shader_shape_t() = default;
    shader_shape_t(const shader_shape_properties_t& p);
    shader_shape_t(
      const fan::str_view_t vertex_shader,
      const fan::str_view_t fragment_shader,
      const fan::vec3& position = POSITION3_WINDOW_CENTER,
      const fan::vec2& size = POSITION2_WINDOW_CENTER
    );
    shader_shape_t(
      const fan::str_view_t fragment_shader, 
      const fan::vec3& position = POSITION3_WINDOW_CENTER,
      const fan::vec2& size = POSITION2_WINDOW_CENTER
    );
    shader_shape_t(
      fan::graphics::shader_t shader, 
      const fan::vec3& position = POSITION3_WINDOW_CENTER,
      const fan::vec2& size = POSITION2_WINDOW_CENTER
    );
  };

  struct arrow_properties_t {
    render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 src = 0;
    fan::vec3 dst = 0;
    fan::color color = fan::colors::white;
    f32_t size = 32.f;
    f32_t thickness = 12.f;
    f32_t spacing = 64.f;
    bool hide_start = false;
    bool hide_end = false;
    bool enable_culling = false;
  };

  struct arrow_t : fan::graphics::shader_shape_t {
    arrow_t() = default;
    arrow_t(const arrow_properties_t& p);

    void set_points(const fan::vec3& src, const fan::vec3& dst);
    void set_hidden_ends(bool hide_start, bool hide_end);
  };

  fan::graphics::shapes::shape_t& arrow(const arrow_properties_t& props);

  struct shadow_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().orthographic_render_view;
    fan::vec3 position = fan::vec3(0, 0, 0);
    int shape = fan::graphics::shapes::shadow_t::rectangle;
    fan::vec2 size = 128.f;
    fan::vec2 rotation_point = fan::vec2(0, 0);
    fan::color color = fan::color(1, 1, 1, 1);
    std::uint32_t flags = 0;
    fan::vec3 angle = fan::vec3(0, 0, 0);
    fan::vec2 light_position = fan::vec2(0, 0);
    f32_t light_radius = 100.f;
    bool enable_culling = true;
  };

  struct shadow_t : fan::graphics::shapes::shape_t {
    shadow_t() = default;
    shadow_t(shadow_properties_t p);
  };

#if defined(FAN_3D)
  struct line3d_properties_t {
    render_view_t* render_view = fan::graphics::ctx().perspective_render_view;
    fan::vec3 src = fan::vec3(0, 0, 0);
    fan::vec3 dst = fan::vec3(10, 10, 10);
    fan::color color = fan::color(1, 1, 1, 1);
    bool blending = true;
  };

  struct line3d_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    line3d_t(line3d_properties_t p = line3d_properties_t());
  };

  struct rectangle3d_properties_t {
    const render_view_t* render_view = fan::graphics::ctx().perspective_render_view;
    fan::vec3 position = 0;
    fan::vec3 size = 1.f;
    fan::color color = fan::colors::white;
    bool blending = true;
  };

  struct rectangle3d_t : fan::graphics::shapes::shape_t {
    //using fan::graphics::shapes::shape_t::shape_t;
    using fan::graphics::shapes::shape_t::operator=;

    rectangle3d_t() = default;
    rectangle3d_t(rectangle3d_properties_t p);
    rectangle3d_t(const fan::vec3& position, const fan::vec3& size, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().perspective_render_view):
      rectangle3d_t(rectangle3d_properties_t{.render_view = render_view, .position = position, .size = size, .color = color})
    {

    }
  };
#endif

  struct aabb_t {
    fan::vec3 center;
    fan::vec2 half_size;
    fan::color color = fan::color(1, 0, 0, 1);
    f32_t depth = 55000;
    std::array<fan::graphics::shapes::shape_t, 4> edges;

    aabb_t() = default;
    aabb_t(const fan::vec3& c, const fan::vec2& hsize, f32_t d = 55000, const fan::color& col = fan::color(1, 0, 0, 1));
  };

  fan::graphics::shapes::shape_t& add_shape_to_immediate_draw(fan::graphics::shapes::shape_t&& s);
  std::uint32_t add_shape_to_static_draw(fan::graphics::shapes::shape_t&& s);
  void remove_static_shape_draw(const fan::graphics::shapes::shape_t& s);
  fan::graphics::shapes::shape_t& rectangle(const rectangle_properties_t& props = {});
  fan::graphics::shapes::shape_t& rectangle(const fan::vec3& position, const fan::vec2& size, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& sprite(const sprite_properties_t& props = {});
  fan::graphics::shapes::shape_t& sprite(const fan::vec3& position, const fan::vec2& size, const fan::graphics::image_t& image, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& sprite(const fan::vec3& position, const fan::vec2& size, const fan::color& single_color);
  fan::graphics::shapes::shape_t& sprite(const fan::vec3& position, const fan::vec2& size, std::initializer_list<fan::color> colors, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& sprite(const fan::vec3& position, const fan::vec2& size, const fan::image::info_t& info, const fan::graphics::image_load_properties_t& p = image_presets::pixel_art(), render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& sprite(const fan::vec3& position, const fan::vec2& size, const std::vector<std::uint8_t>& data, const fan::vec2ui& tex_size, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view, int channels = 4);
  fan::graphics::shapes::shape_t& unlit_sprite(const unlit_sprite_properties_t& props = {});
  fan::graphics::shapes::shape_t& unlit_sprite(const fan::vec3& position, const fan::vec2& size, const fan::graphics::image_t& image, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& unlit_sprite(const fan::vec3& position, const fan::vec2& size, const fan::color& single_color);
  fan::graphics::shapes::shape_t& unlit_sprite(const fan::vec3& position, const fan::vec2& size, std::initializer_list<fan::color> colors, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& unlit_sprite(const fan::vec3& position, const fan::vec2& size, const std::vector<std::uint8_t>& data, const fan::vec2ui& tex_size, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view, int channels = 4);
  fan::graphics::shapes::shape_t& unlit_sprite(const fan::vec3& position, const fan::vec2& size, const fan::image::info_t& info, const fan::graphics::image_load_properties_t& p = image_presets::pixel_art(), render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);

  fan::graphics::shapes::shape_t& line(const line_properties_t& props = {});
  fan::graphics::shapes::shape_t& line(const fan::vec3& src, const fan::vec3& dst, const fan::color& color = fan::colors::white, f32_t thickness = line_properties_t().thickness, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  // draws for one frame, like line(): an arc around center.xy from angle a0 to a1 (radians, +angle turns the
  // same way as set_angle) with an arrow head at a1, at depth center.z
  void arc_arrow(const fan::vec3& center, f32_t radius, f32_t a0, f32_t a1, const fan::color& color = fan::colors::white, f32_t thickness = 3.f, f32_t head = 9.f, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& light(const light_properties_t& props = {});
  fan::graphics::shapes::shape_t& light(const fan::vec3& position, const fan::vec2& size, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& circle(const circle_properties_t& props = {});
  fan::graphics::shapes::shape_t& circle(const fan::vec3& position, f32_t radius = circle_properties_t{}.radius, const fan::color& color = fan::colors::white, render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
  fan::graphics::shapes::shape_t& capsule(const capsule_properties_t& props = {});
  fan::graphics::shapes::shape_t& polygon(const polygon_properties_t& props = {});
  fan::graphics::shapes::shape_t& grid(const grid_properties_t& props = {});

#if defined(FAN_PHYSICS_2D)
  void aabb(const fan::physics::aabb_t& b, f32_t depth = 55000, const fan::color& c = fan::color(1, 0, 0, 1), f32_t thickness = line_properties_t().thickness, render_view_t* render_view = &fan::graphics::get_orthographic_render_view());
  void aabb(const fan::graphics::shapes::shape_t& s, f32_t depth = 55000, const fan::color& c = fan::color(1, 0, 0, 1), f32_t thickness = line_properties_t().thickness, render_view_t* render_view = &fan::graphics::get_orthographic_render_view());
  void aabb(const fan::vec2& min, const fan::vec2& max, f32_t depth, const fan::color& c = fan::colors::white, f32_t thickness = line_properties_t().thickness, render_view_t* render_view = &fan::graphics::get_orthographic_render_view());
  void aabb(const fan::vec2& min, const fan::vec2& max, f32_t thickness = line_properties_t().thickness, render_view_t* render_view = &fan::graphics::get_orthographic_render_view());
#endif

  void rectangle_bordered(fan::vec3 pos, fan::vec2 outer_size, fan::color outer_col, fan::vec2 inner_size, fan::color inner_col, fan::graphics::render_view_t* rv = fan::graphics::ctx().orthographic_render_view);

  inline constexpr f32_t default_float_value = 100000.1234;

  struct sprite_sheet_config_t {
    std::string path;
    bool loop = true;
    bool start = true;
  };

#if defined(FAN_JSON)
  fan::graphics::shape_t shape_from_json(
    std::string_view json_path,
    const std::source_location& callers_path = std::source_location::current()
  );
  std::vector<fan::graphics::shape_t> shapes_from_json(
    std::string_view json_path,
    const std::source_location& callers_path = std::source_location::current()
  );
  fan::graphics::shape_t shapes_children_from_json(
    std::string_view json_path,
    const std::source_location& callers_path = std::source_location::current()
  );
  void resolve_json_image_paths(
    fan::json& out,
    std::string_view json_path,
    const std::source_location& callers_path = std::source_location::current()
  );
  fan::graphics::sprite_t sprite_sheet_from_json(
    const sprite_sheet_config_t flags,
    const std::source_location& callers_path = std::source_location::current()
  );
  fan::graphics::shape_t particles_load(
    std::string_view path,
    const std::source_location& callers_path = std::source_location::current()
  ) {
    return fan::graphics::shape_from_json(path, callers_path);
  }
#endif

  fan::graphics::shapes::polygon_t::properties_t create_hexagon(f32_t radius, const fan::color& color = fan::colors::white);
  // for line
  fan::line3 get_highlight_positions(const fan::vec3& op_, const fan::vec2& os, int index);



  // character -> color for image_from_text, characters without a color stay transparent
  struct text_palette_t {
    std::array<fan::color, 128> colors{};
    std::array<bool, 128> used{};

    text_palette_t() = default;
    text_palette_t(std::initializer_list<std::pair<char, fan::color>> entries) {
      for (auto& e : entries) set(e.first, e.second);
    }
    void set(char ch, const fan::color& c) {
      std::uint8_t i = (std::uint8_t)ch & 127;
      colors[i] = c;
      used[i] = true;
    }
  };

  // Scale2x (EPX) pixel-art upscale: doubles the size and rounds staircase diagonals instead of blurring
  inline std::vector<fan::color> scale2x(std::span<const fan::color> src, std::size_t w, std::size_t h) {
    auto same = [](const fan::color& a, const fan::color& b) {
      return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
    };
    std::vector<fan::color> out(w * h * 4);
    for (std::size_t y = 0; y < h; ++y) {
      for (std::size_t x = 0; x < w; ++x) {
        const fan::color& p = src[y * w + x];
        const fan::color& a = y > 0 ? src[(y - 1) * w + x] : p;
        const fan::color& b = x + 1 < w ? src[y * w + x + 1] : p;
        const fan::color& c = x > 0 ? src[y * w + x - 1] : p;
        const fan::color& d = y + 1 < h ? src[(y + 1) * w + x] : p;
        std::size_t o = (y * 2) * (w * 2) + x * 2;
        out[o] = same(c, a) && !same(c, d) && !same(a, b) ? a : p;
        out[o + 1] = same(a, b) && !same(a, c) && !same(b, d) ? b : p;
        out[o + w * 2] = same(d, c) && !same(d, b) && !same(c, a) ? c : p;
        out[o + w * 2 + 1] = same(b, d) && !same(b, a) && !same(d, c) ? d : p;
      }
    }
    return out;
  }

  // pixel art from rows of text, one character per pixel. width 0 = longest row, longer rows are clipped.
  // scale2x_passes doubles the texture resolution per pass with Scale2x (2 = 4x)
  inline image_t image_from_text(std::span<const char* const> rows, const text_palette_t& palette, bool flip_x = false, std::size_t width = 0, int scale2x_passes = 0) {
    if (width == 0) {
      for (const char* r : rows) width = std::max(width, std::strlen(r));
    }
    if (width == 0 || rows.empty()) {
      return image_t();
    }
    std::vector<fan::color> px(width * rows.size(), fan::color(0, 0, 0, 0));
    for (std::size_t y = 0; y < rows.size(); ++y) {
      for (std::size_t x = 0; x < width && rows[y][x]; ++x) {
        std::uint8_t i = (std::uint8_t)rows[y][x] & 127;
        if (palette.used[i]) {
          px[y * width + (flip_x ? width - 1 - x : x)] = palette.colors[i];
        }
      }
    }
    std::size_t height = rows.size();
    for (int i = 0; i < scale2x_passes; ++i) {
      px = scale2x(px, width, height);
      width *= 2;
      height *= 2;
    }
    return image_t(std::span<const fan::color>(px), fan::vec2ui((std::uint32_t)width, (std::uint32_t)height));
  }

  // CPU-side RGBA pixels shown as one pixel-art sprite: write with set(), then upload() once per frame
  struct pixel_canvas_t {
    fan::vec2ui size = 0;
    std::vector<std::uint8_t> pixels;
    image_t image;
    sprite_t sprite;

    void open(const fan::vec2ui& pixel_size, const fan::vec3& center, const fan::vec2& half_size) {
      size = pixel_size;
      pixels.assign((std::size_t)size.x * size.y * 4, 255);
      image = image_t(fan::vec2i((int)size.x, (int)size.y), 4, image_presets::pixel_art());
      sprite = sprite_t{ {
        .position = center,
        .size = half_size,
        .image = image,
      } };
    }
    void set(std::uint32_t x, std::uint32_t y, std::uint32_t rgb, std::uint8_t alpha = 255) {
      if (x >= size.x || y >= size.y) {
        return;
      }
      std::uint8_t* p = &pixels[((std::size_t)y * size.x + x) * 4];
      p[0] = (rgb >> 16) & 255;
      p[1] = (rgb >> 8) & 255;
      p[2] = rgb & 255;
      p[3] = alpha;
    }
    void upload() {
      image.update(pixels.data(), 4);
    }
  };

#endif
}

export namespace fan::graphics {
  struct interactive_camera_t {
    interactive_camera_t(const interactive_camera_t&) = delete;
    interactive_camera_t(interactive_camera_t&&) = delete;
    interactive_camera_t& operator=(interactive_camera_t&&) = delete;
    interactive_camera_t& operator=(const interactive_camera_t&) = delete;

    operator render_view_t*();
    void reset();
    void reset_view();
    void update();
    void create(
      fan::graphics::camera_t camera_nr = fan::graphics::get_orthographic_render_view().camera,
      fan::graphics::viewport_t viewport_nr = fan::graphics::get_orthographic_render_view().viewport,
      f32_t new_zoom = 1.f,
      const fan::vec2& initial_pos = -0xFAFA
    );
    void create(const fan::graphics::render_view_t& render_view, f32_t new_zoom = 1.f);
    void create_default(f32_t zoom = 1.f);
    explicit interactive_camera_t(bool) :
      interactive_camera_t(
        fan::graphics::get_orthographic_render_view().camera,
        fan::graphics::get_orthographic_render_view().viewport,
        1, fan::vec2(0)
      ){}
    interactive_camera_t(f32_t zoom);
    interactive_camera_t(
      fan::graphics::camera_t camera_nr = fan::graphics::get_orthographic_render_view().camera,
      fan::graphics::viewport_t viewport_nr = fan::graphics::get_orthographic_render_view().viewport,
      f32_t new_zoom = 1,
      const fan::vec2& initial_pos = -0xFAFA
    );
    interactive_camera_t(const fan::graphics::render_view_t& render_view, f32_t new_zoom = 1.f);
    ~interactive_camera_t();

    fan::vec2 get_initial_position() const;
    void set_initial_position(const fan::vec2& position);
    fan::vec2 get_position() const;
    void set_position(const fan::vec2& position);
    void set_center(const fan::vec2& center);
    fan::vec2 get_center() const;
    f32_t get_zoom() const;
    void set_zoom(f32_t new_zoom);
    fan::vec2 get_size() const;
    fan::vec4 get_ortho() const;
    fan::vec2 get_viewport_size() const;
    // visible world rectangle {min, max} from viewport size, zoom and camera center
    std::pair<fan::vec2, fan::vec2> get_visible_bounds() const;

    // camera effects
    void shake(f32_t intensity, f32_t duration);
    void bump(fan::vec2 direction, f32_t distance, f32_t duration);
    void bump_zoom(f32_t amount, f32_t duration);
    void flash(f32_t alpha, f32_t duration);
    void flashbang(f32_t duration);
    f32_t get_flash_alpha() const;
    void update_fx(f32_t dt);

    fan::vec2 old_window_size {};
    fan::vec2 camera_offset {};
    fan::graphics::render_view_t render_view;
    fan::window_t::resize_handle_t resize_callback_nr;
    fan::window_t::buttons_handle_t button_cb_nr;
    fan::window_t::mouse_motion_handle_t mouse_motion_nr;
    fan::graphics::update_callback_nr_t uc_nr;
    fan::vec2 initial_position = 0;
    fan::vec2i lock_axis {0, 0};
    bool ignore_input = false;
    bool zoom_on_window_resize = true;
    bool pan_with_middle_mouse = true;
    bool clicked_inside_viewport = false;

    // effect state (managed by shake/bump/flash/update_fx)
    f32_t fx_shake_timer = 0;
    f32_t fx_shake_duration = 0;
    f32_t fx_shake_intensity = 0;
    f32_t fx_bump_timer = 0;
    f32_t fx_bump_duration = 0;
    fan::vec2 fx_bump_offset;
    f32_t fx_bump_zoom_amount = 0;
    f32_t fx_bump_zoom_base = 0;
    f32_t fx_bump_zoom_timer = 0;
    f32_t fx_bump_zoom_duration = 0;
    f32_t fx_flash_alpha = 0;
    f32_t fx_flash_timer = 0;
    f32_t fx_flash_duration = 0;
  };

  struct world_window_t {
    world_window_t();
    void update(
      const fan::vec2& viewport_pos = 0,
      const fan::vec2& viewport_size = fan::window::get_size()
    );
    operator render_view_t*();

    render_view_t render_view;
    fan::graphics::interactive_camera_t cam;
  };

  struct image_divider_t {
    struct image_t {
      fan::vec2 uv_pos;
      fan::vec2 uv_size;
      fan::graphics::image_t image;
    };

    struct image_click_t {
      int highlight = 0;
      int count_index;
    };


    fan::graphics::image_t root_image{fan::graphics::ctx().default_texture};
    std::vector<std::vector<image_t>> images;

    image_divider_t();
  };

#if defined(FAN_2D)

  fan::graphics::shapes::polygon_t::properties_t create_sine_ground(const fan::vec2& position, f32_t amplitude, f32_t frequency, f32_t width, f32_t groundWidth);
  std::vector<fan::vec2> ground_points(const fan::vec2& position, f32_t amplitude, f32_t frequency, f32_t width, f32_t groundWidth);

  struct trail_segment_t {
    fan::graphics::polygon_t polygon;
    std::vector<fan::vec3> points;
    std::vector<fan::graphics::vertex_t> vertices;
    std::uint64_t creation_time;
    f32_t base_alpha;
  };

  struct trail_t {
    void set_point(const fan::vec3& point, f32_t drift_intensity);
    void update();

    trail_t();
    ~trail_t();

    std::vector<trail_segment_t> trails;
    fan::color color = fan::colors::black.set_alpha(0.5);
    f32_t thickness = 2.f;
    std::uint64_t fade_duration = 2e9;
    std::uint64_t max_trail_lifetime = 5e9;
    bool persistent = false;
    fan::graphics::update_callback_nr_t update_callback_nr;
  };

  f32_t get_depth_from_y(const fan::vec2& position, f32_t tile_size_y);
  f32_t get_player_depth_from_y(const fan::vec2& position, f32_t size_y, f32_t tile_size_y);

  struct tilemap_t {
    tilemap_t() = default;
    tilemap_t(const fan::vec2& tile_size,
      const fan::color& color,
      const fan::vec2& area = fan::window::get_size(),
      const fan::vec3& offset = fan::vec3(0),
      render_view_t* render_view = fan::graphics::ctx().orthographic_render_view
    );

    fan::vec2i get_cell_count();

    template <typename T>
    fan::graphics::shapes::shape_t& operator[](const fan::vec2_wrap_t<T>& v);

    // flat access, 0 .. tile_count() - 1, row by row
    fan::graphics::shapes::shape_t& operator[](int index) {
      fan::vec2i c = fan::index_to_cell(index, get_cell_count());
      return shapes[c.y][c.x];
    }
    int tile_count() {
      fan::vec2i c = get_cell_count();
      return c.x * c.y;
    }

    // exactly cells.x * cells.y square tiles, as big as fits in area
    static tilemap_t from_cells(
      const fan::vec2i& cells,
      const fan::color& color,
      const fan::vec2& area = fan::window::get_size(),
      const fan::vec3& offset = fan::vec3(0),
      render_view_t* render_view = fan::graphics::ctx().orthographic_render_view
    ) {
      f32_t t = std::min(area.x / cells.x, area.y / cells.y);
      // +0.5 tile so create's floor(area / t) can't round cells.x * t / t down to cells.x - 1
      return tilemap_t(fan::vec2(t, t), color, fan::vec2((cells.x + 0.5f) * t, (cells.y + 0.5f) * t), offset, render_view);
    }

    // near-square grid with at least n tiles: ceil(sqrt(n)) columns, only as many rows as needed
    static tilemap_t from_count(
      int n,
      const fan::color& color,
      const fan::vec2& area = fan::window::get_size(),
      const fan::vec3& offset = fan::vec3(0),
      render_view_t* render_view = fan::graphics::ctx().orthographic_render_view
    ) {
      n = std::max(1, n);
      int cols = (int)std::ceil(std::sqrt((f64_t)n));
      int rows = (n + cols - 1) / cols;
      return from_cells(fan::vec2i(cols, rows), color, area, offset, render_view);
    }

    void add_wall(const fan::vec2i& cell, fan::pathfind::generator& gen);
    void remove_wall(const fan::vec2i& cell, fan::pathfind::generator& gen);
    void fill_colors(const fan::color& c);
    void reset_colors(const fan::color& color);
    void set_source(const fan::vec2i& cell, const fan::color& color);
    void set_destination(const fan::vec2i& cell, const fan::color& color);
    void highlight_path(
      const fan::pathfind::coordinate_list& path,
      const fan::color& color
    );
    fan::pathfind::coordinate_list find_path(
      const fan::vec2i& src,
      const fan::vec2i& dst,
      fan::pathfind::generator& gen,
      fan::pathfind::heuristic_function heuristic,
      bool diagonal
    );
    void create(
      const fan::vec2& tile_size,
      const fan::color& color,
      const fan::vec2& area = fan::window::get_size(),
      const fan::vec3& offset = fan::vec3(0),
      render_view_t* render_view = fan::graphics::ctx().orthographic_render_view
    );
    void set_tile_color(const fan::vec2i& pos, const fan::color& c);
    void set_tile_image(const fan::vec2i& pos, fan::graphics::image_t image);
    static constexpr f32_t circle_overlap(f32_t r, f32_t i0, f32_t i1);
    void highlight_circle(const fan::graphics::shapes::shape_t& circle, const fan::color& highlight_color);
    void highlight_line(const fan::graphics::shapes::shape_t& line,
      const fan::color& color,
      render_view_t* render_view = fan::graphics::ctx().orthographic_render_view);
    void highlight(const fan::graphics::shapes::shape_t& shape, const fan::color& color);
    shape_t& get_tile(const fan::vec2i& pos);
    bool in_bounds(const fan::vec2i& pos) const;
    fan::vec2i to_grid(const fan::vec2& world_pos) const;

    std::vector<std::vector<fan::vec2>> positions;
    std::vector<std::vector<fan::graphics::shapes::shape_t>> shapes;
    fan::vec2 size;
    fan::vec2 tile_size;
    std::unordered_set<fan::vec2i> wall_cells;
  };

  struct terrain_palette_t {
    constexpr terrain_palette_t() {
      stops = {
        { 50,  fan::color::from_rgba(0x003eb2ff) },
        { 80,  fan::color::from_rgba(0x0952c6ff) },
        { 100, fan::color::from_rgba(0x726231ff) },
        { 150, fan::color::from_rgba(0xa49463ff) },
        { 200, fan::color::from_rgba(0x3c6114ff) },
        { 250, fan::color::from_rgba(0x4f6b31ff) },
        { 300, fan::color::from_rgba(0xffffffff) }
      };
    }

    fan::color get(int value) const;

    std::vector<std::pair<int, fan::color>> stops;
  };

  void generate_mesh(
    const vec2& noise_size,
    const std::vector<std::uint8_t>& noise_data,
    const fan::graphics::image_t& texture,
    std::vector<fan::graphics::shape_t>& out_mesh,
    const terrain_palette_t& palette,
    const sprite_properties_t& cp = {}
  );

  fan::event::task_t async_generate_mesh(
    vec2 noise_size,
    const std::vector<std::uint8_t>& noise_data,
    const fan::graphics::image_t& texture,
    std::vector<fan::graphics::shape_t>& out_mesh,
    const terrain_palette_t& palette,
    sprite_properties_t cp = {}
  );

#endif
}

export namespace fan {
  struct movement_e {
    fan_enum_string(
      ,
      left,
      right,
      up,
      down
    );
  };
}

export namespace fan::image {
  struct plane_split_t {
    void* planes[3] {};
    operator void** () { return planes; }
    operator const void* const* () const { return planes; }
  };

  plane_split_t plane_split(void* pixel_data, const fan::vec2ui& size, std::uint32_t format);
  plane_split_t plane_split(const std::vector<std::vector<std::uint8_t>>& planes);
}

#if defined(FAN_2D)

export namespace fan::graphics {
  struct tile_world_generator_t {
    bool is_solid(int x, int y);
    int count_neighbors(int x, int y);
    void iterate();
    void init_tile_world();
    void init();

    std::vector<bool> tiles;
    fan::vec2i map_size = 64;
    f32_t cell_size = 32;
    f32_t initial_fill = 0.45f;
  };

  namespace effects {
    struct particle_pool_t {
      template<std::size_t N>
      struct pool_t {
      #if defined (FAN_JSON)
        void from_json(
          const std::string& path,
          const std::source_location& callers_path = std::source_location::current()
        ) {
          auto base = fan::graphics::shape_from_json(path, callers_path);
          base.stop_particles();
          base.set_dynamic();
          std::fill(std::begin(particles), std::end(particles), base);
        }
      #endif

        void spawn_at(const fan::vec3& position) {
          particles[current_index].start_particles();
          particles[current_index].set_position(position);
          current_index = (current_index + 1) % N;
        }

        fan::graphics::shape_t particles[N];
        std::size_t current_index = 0;
      };
    };
  }

  template<typename user_shape_t, typename sim_data_t, int n>
  struct particle_pool_t {
    struct particle_t : sim_data_t {
      shape_t shape;
    };

    particle_pool_t() {
      for (int i = 0; i < n; ++i) {
        fan::graphics::shapes::circle_t::properties_t p;
        p.position = fan::vec3(-99999, -99999, 0xfff);
        p.radius = 1.f;
        p.color = fan::colors::transparent;
        slots[i].shape = shape_t(p, false);
        slots[i].shape.set_visible(false);
        next[i] = i + 1;
        active[i] = false;
      }
      next[n - 1] = -1;
      free_head = 0;
    }

    template<typename shape_props_t, typename sim_init_fn_t>
    particle_t* spawn(shape_props_t&& shape_fn, sim_init_fn_t&& sim_fn) {
      int i = free_head;
      if (i == -1) return nullptr;
      free_head = next[i];

      auto& p = slots[i];
      p.shape.set_visible(true);
      shape_fn(p.shape);
      sim_fn(static_cast<sim_data_t&>(p));

      active[i] = true;
      return &p;
    }

    template<typename update_fn_t>
    void update_and_cull(f32_t dt, update_fn_t&& fn) {
      for (int i = 0; i < n; ++i) {
        if (!active[i]) continue;

        bool alive = fn(slots[i], dt);
        if (!alive) {
          slots[i].shape.set_visible(false);
          slots[i].shape.set_position(fan::vec3(-99999, -99999, 0xfff));

          active[i] = false;
          next[i] = free_head;
          free_head = i;
        }
      }
    }

    particle_t slots[n];
    int next[n];
    bool active[n] = {};
    int free_head = 0;
  };

  enum class polyline_join_t {
    miter,
    bevel,
    round
  };

  enum class polyline_cap_t {
    none,
    square,
    round
  };

  struct polyline_properties_t {
    std::span<const fan::vec2> points;
    f32_t thickness;
    fan::color color = fan::colors::white;
    f32_t depth = 0.f;
    polyline_join_t join = polyline_join_t::round;
    polyline_cap_t cap_start = polyline_cap_t::round;
    polyline_cap_t cap_end = polyline_cap_t::round;
  };

  void polyline_build(const polyline_properties_t& props, std::vector<vertex_t>& out);

  struct polyline_t {
    void set(const polyline_properties_t& props);

    operator polygon_t&() { return mesh; }

    polygon_t mesh;
  };

  // for drawing repeated tile images
  void update_infinite_tiled_sprite(
    shape_t& sprite,
    fan::vec2 tile_size,
    fan::vec2 world_size
  );

  template<typename T, int N>
  struct shape_pool_t {
    shape_pool_t() {
      shapes.reserve(N);
      for (int i = 0; i < N; ++i) {
        shapes.push_back(T {{
          .position = fan::vec3(-99999, -99999, 0xfff),
          .radius = 0.f,
          .color = fan::colors::white
        }});
        next[i] = i + 1;
      }
      next[N - 1] = -1;
      free_head = 0;
    }
    int acquire() {
      if (free_head == -1) return -1;
      int i = free_head;
      free_head = next[i];
      return i;
    }
    void release(int i) {
      shapes[i].set_radius(0.f);
      shapes[i].set_position(fan::vec3(-99999, -99999, 0xfff));
      next[i] = free_head;
      free_head = i;
    }
    T& operator[](int i) { return shapes[i]; }
    int size() const { return N; }

    std::vector<T> shapes;
    int next[N];
    int free_head = 0;
  };
  template<typename pool_t, typename fn_t>
  void emit_radial(pool_t& pool, fan::vec2 pos, int count, f32_t speed_min, f32_t speed_max, fn_t&& per_particle) {
    for (int i = 0; i < count; ++i) {
      f32_t angle = fan::random::value(0.f, fan::math::pi * 2.f);
      f32_t speed = fan::random::value(speed_min, speed_max);
      fan::vec2 vel = {std::cos(angle) * speed, std::sin(angle) * speed};
      per_particle(pool, pos, vel);
    }
  }

  template <typename shape_type_t = fan::graphics::shapes::particles_t>
  struct gpu_particle_system_t {
    std::vector<fan::graphics::shape_t> emitters;

    template <typename cb_t>
    void spawn(const cb_t& cb) {
      typename shape_type_t::properties_t p;
      cb(p);
      emitters.push_back(p);
      emitters.back().start_particles();
    }

    void spawn(const typename shape_type_t::properties_t& p) {
      emitters.push_back(p);
      emitters.back().start_particles();
    }

#if defined(FAN_JSON)
    void spawn_from_json(std::string_view json_path, const fan::vec3& position) {
      emitters.push_back(fan::graphics::shape_from_json(json_path));
      emitters.back().set_position(position);
      emitters.back().start_particles();
    }
#endif

    void update(f32_t) {
      for (int i = 0; i < emitters.size(); ) {
        void* data = emitters[i].GetData(fan::graphics::g_shapes->shaper);
        if (!data) {
          ++i;
          continue;
        }
        auto& ri = *(typename shape_type_t::ri_t*)data;
        f32_t current_time = f32_t(f64_t(fan::time::now() - ri.begin_time) / 1e9);
        f32_t max_alive_time = ri.alive_time * (1.f + std::abs(ri.lifetime_random));
        f32_t cycle = std::max(0.f, ri.alive_time + ri.respawn_time);
        f32_t emitter_lifetime = max_alive_time + cycle;
        if constexpr (requires { ri.nested_trail; }) {
          emitter_lifetime += std::max(0.f, ri.nested_trail.z);
        }

        if (ri.loop) {
          if (ri.loop_disabled_time > 0) {
            if (current_time > ri.loop_disabled_time + emitter_lifetime + 0.033f) {
              emitters[i].erase();
              std::swap(emitters[i], emitters.back());
              emitters.pop_back();
            } else {
              ++i;
            }
          } else {
            f32_t elapsed = current_time - ri.loop_enabled_time;
            if (elapsed > emitter_lifetime + 0.033f) {
              ri.loop_disabled_time = ri.loop_enabled_time + ri.alive_time;
              ++i;
            } else {
              ++i;
            }
          }
        } else {
          f32_t elapsed = current_time - ri.loop_enabled_time;
          if (elapsed > emitter_lifetime + 0.033f) {
            emitters[i].erase();
            std::swap(emitters[i], emitters.back());
            emitters.pop_back();
          } else {
            ++i;
          }
        }
      }
    }

    std::size_t size() const {
      return emitters.size();
    }

    bool empty() const {
      return emitters.empty();
    }

    void clear() {
      for (auto& emitter : emitters) {
        emitter.erase();
      }
      emitters.clear();
    }

    void erase(std::size_t i) {
      emitters[i].erase();
      std::swap(emitters[i], emitters.back());
      emitters.pop_back();
    }

    auto begin() { return emitters.begin(); }
    auto end() { return emitters.end(); }
    auto begin() const { return emitters.begin(); }
    auto end() const { return emitters.end(); }

    fan::graphics::shape_t& operator[](std::size_t i) {
      return emitters[i];
    }

    const fan::graphics::shape_t& operator[](std::size_t i) const {
      return emitters[i];
    }

    void spawn_explosion(fan::vec3 pos, fan::color base_col, int count, image_t image) {
      spawn([=](auto& p) {
        p.loop = false;
        p.position = pos;
        p.count = count;
        p.alive_time = fan::random::value(0.4f, 1.2f);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(150.f, 800.f); 
        p.end_velocity = fan::vec2(5.f, 20.f); 
        p.expansion_power = 1.0f;
        p.start_size = fan::vec2(16.f);
        p.end_size = fan::vec2(0.f);
        p.begin_color = base_col;
        p.end_color = base_col.set_alpha(0.0f);
        p.color_random_range = fan::vec4(0.2f);
        p.shape = shape_type_t::shapes_e::circle;
        p.start_spread = fan::vec2(0, 0);
        p.end_spread = fan::vec2(0, 0);
        p.angle = fan::vec3(0,0,0);
        p.begin_angle = 0;
        p.end_angle = 6.283185f; 
        p.start_angle_velocity = fan::vec3(0, 0, 0);
        p.image = image;
      });
    }

    void spawn_fire(fan::vec3 pos, int count, image_t image) {
      spawn([=](auto& p) {
        p.loop = false;
        p.position = pos;
        p.count = count;
        p.alive_time = fan::random::value(0.01f, 0.05f);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(0.f, 150.f);
        p.end_velocity = fan::vec2(0.f, 50.f);
        p.expansion_power = 1.2f;
        p.start_size = fan::vec2(20.f);
        p.end_size = fan::vec2(0.f);
        p.begin_color = fan::color(1.0f, 0.5f, 0.1f, 1.0f); // Orange-red
        p.end_color = fan::color(1.0f, 0.1f, 0.0f, 0.0f);
        p.color_random_range = fan::vec4(0.1f);
        p.shape = shape_type_t::shapes_e::circle;
        p.start_spread = fan::vec2(0.f, 10.f);
        p.end_spread = fan::vec2(0.f, 10.f);
        p.start_angle_velocity = fan::vec3(0, 0, 0);
        p.image = image;
      });
    }

    struct smoke_config_t {
      f32_t start_size = 10.f;
      f32_t end_size = 40.f;
      f32_t alpha = 0.4f;
      f32_t begin_angle = -1.0f;
      f32_t end_angle = 1.0f;
      f32_t alive_time_min = 1.0f;
      f32_t alive_time_max = 3.0f;

      static smoke_config_t puff(f32_t alive_min, f32_t alive_max, f32_t start_sz, f32_t end_sz, f32_t alpha_val) {
        smoke_config_t c;
        c.alive_time_min = alive_min;
        c.alive_time_max = alive_max;
        c.start_size = start_sz;
        c.end_size = end_sz;
        c.alpha = alpha_val;
        return c;
      }
    };

    void spawn_smoke(fan::vec3 pos, int count, image_t image, const smoke_config_t& cfg = {}) {
      spawn([=](auto& p) {
        p.loop = false;
        p.position = pos;
        p.count = count;
        p.alive_time = fan::random::value(cfg.alive_time_min, cfg.alive_time_max);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(20.f, 60.f);
        p.end_velocity = fan::vec2(5.f, 20.f);
        p.expansion_power = 0.8f;
        p.start_size = fan::vec2(cfg.start_size);
        p.end_size = fan::vec2(cfg.end_size);
        p.begin_color = fan::color(0.25f, 0.25f, 0.25f, cfg.alpha);
        p.end_color = fan::color(0.1f, 0.1f, 0.1f, 0.0f);
        p.color_random_range = fan::vec4(0);
        p.shape = shape_type_t::shapes_e::circle;
        p.start_spread = fan::vec2(0.f, 15.f);
        p.end_spread = fan::vec2(0.f, 50.f);
        p.angle = fan::vec3(0,0,0);
        p.begin_angle = cfg.begin_angle;
        p.end_angle = cfg.end_angle;
        p.start_angle_velocity = fan::vec3(0, 0, 0);
        p.image = image;
      });
    }

    void spawn_footstep_dust(fan::vec3 feet_pos, f32_t x_offset, int count, image_t& img,
      f32_t alive_min, f32_t alive_max) {
      auto cfg = smoke_config_t::puff(alive_min, alive_max, 15.f, 50.f, 0.25f);
      if (!img.valid()) return;
      spawn_smoke(feet_pos - fan::vec3(x_offset, 0, 0), count, img, cfg);
      spawn_smoke(feet_pos + fan::vec3(x_offset, 0, 0), count, img, cfg);
    }

    void spawn_spark(fan::vec3 pos, fan::color spark_col, int count) {
      spawn([&](auto& p) {
        p.loop = false;
        p.position = pos;
        p.count = count;
        p.alive_time = fan::random::value(0.1f, 0.4f);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(0.f, 1000.f);
        p.end_velocity = fan::vec2(0.f, 300.f);
        p.expansion_power = 2.0f; // fast deceleration
        p.start_size = fan::vec2(6.f);
        p.end_size = fan::vec2(0.f);
        p.begin_color = spark_col;
        p.end_color = spark_col.set_alpha(0.0f);
        p.color_random_range = fan::vec4(0.3f);
        p.shape = shape_type_t::shapes_e::circle;
        p.start_spread = fan::vec2(0, 0);
        p.end_spread = fan::vec2(0, 0);
        p.angle = fan::vec3(0,0,0);
        p.start_angle_velocity = fan::vec3(0, 0, 0);
      });
    }

    void spawn_fountain(fan::vec2 pos, fan::color water_col, int count) {
      spawn([&](auto& p) {
        p.loop = false;
        p.position = fan::vec3(pos, 0);
        p.count = count;
        p.alive_time = fan::random::value(0.8f, 2.0f);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(100.f, 300.f); 
        p.end_velocity = fan::vec2(100.f, 300.f); 
        p.expansion_power = 1.0f;
        p.start_size = fan::vec2(8.f);
        p.end_size = fan::vec2(4.f);
        p.begin_color = water_col;
        p.end_color = water_col.set_alpha(0.0f);
        p.color_random_range = fan::vec4(0.1f);
        p.shape = shape_type_t::shapes_e::circle;
        p.start_spread = fan::vec2(5.f, 5.f);
        p.end_spread = fan::vec2(50.f, 100.f);
        p.angle = fan::vec3(0,0,0);
        p.begin_angle = -0.3f; // upwards
        p.end_angle = 0.3f;
        p.start_angle_velocity = fan::vec3(0, 0, 0);
      });
    }

    void spawn_implosion(fan::vec2 pos, fan::color base_col, int count) {
      spawn([&](auto& p) {
        p.loop = false;
        p.position = fan::vec3(pos, 0);
        p.count = count;
        p.alive_time = fan::random::value(0.4f, 1.0f);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(-800.f, -150.f); // negative velocity for inward motion
        p.end_velocity = fan::vec2(0.f, 0.f);
        p.expansion_power = 1.0f;
        p.start_size = fan::vec2(0.f);
        p.end_size = fan::vec2(24.f); // grows as it collapses
        p.begin_color = base_col.set_alpha(0.0f);
        p.end_color = base_col;
        p.color_random_range = fan::vec4(0.2f);
        p.shape = shape_type_t::shapes_e::circle;
        p.start_spread = fan::vec2(200.f, 200.f);
        p.end_spread = fan::vec2(0.f, 0.f);
        p.angle = fan::vec3(0,0,0);
        p.begin_angle = 0;
        p.end_angle = 6.283185f;
        p.start_angle_velocity = fan::vec3(0, 0, 0);
      });
    }

    void spawn_rain(fan::vec2 pos, fan::vec2 area_size, int count) {
      spawn([&](auto& p) {
        p.loop = false;
        p.position = fan::vec3(pos, 0);
        p.count = count;
        p.alive_time = fan::random::value(1.0f, 2.0f);
        p.respawn_time = -p.alive_time;
        p.start_velocity = fan::vec2(400.f, 800.f);
        p.end_velocity = fan::vec2(400.f, 800.f);
        p.expansion_power = 1.0f;
        p.start_size = fan::vec2(2.f, 10.f);
        p.end_size = fan::vec2(2.f, 10.f);
        p.begin_color = fan::color(0.5f, 0.7f, 1.0f, 0.6f);
        p.end_color = fan::color(0.5f, 0.7f, 1.0f, 0.6f);
        p.color_random_range = fan::vec4(0.05f);
        p.shape = shape_type_t::shapes_e::circle; // or rectangle if available
        p.start_spread = area_size;
        p.end_spread = area_size;
        p.angle = fan::vec3(0,0,0);
        p.begin_angle = 1.5707f; // roughly PI/2 (straight down)
        p.end_angle = 1.5707f;
        p.start_angle_velocity = fan::vec3(0, 0, 0);
      });
    }
  };

  struct trail_particle_t {
    fan::vec2 pos;
    fan::vec2 vel;
    f32_t life;
    f32_t max_life;
    f32_t base_radius;
    f32_t render_radius;
    f32_t render_alpha;
  };

  struct trail_particle_updater_t {
    trail_particle_updater_t(f32_t gravity = 0.f, int z = 0)
      : gravity(gravity), z(z) {}

    template<typename T>
    bool operator()(T& t, f32_t dt) const {
      t.life -= dt;
      if (t.life <= 0.f) return false;

      t.vel.y += gravity * dt;
      t.pos += t.vel * dt;

      f32_t frac = std::max(0.f, t.life / t.max_life);

      t.shape.set_position(fan::vec3(t.pos, z));
      t.shape.set_radius(t.base_radius * (0.3f + frac * 0.7f));

      fan::color c = t.shape.get_color();
      c.a = frac * 0.8f;
      t.shape.set_color(c);
      t.shape.set_outline_color(c);

      return true;
    }

    f32_t gravity;
    int z;
  };


  template<typename pool_t>
  void spawn_trail(pool_t& pool, fan::vec2 pos, fan::vec2 parent_vel, fan::color col, f32_t radius, f32_t lifetime, int z) {
    pool.spawn(
      [&](shape_t& shape) {
      fan::color tc = col; tc.a = 0.8f;
      shape.set_position(fan::vec3(pos, z));
      shape.set_radius(radius);
      shape.set_color(tc);
      shape.set_outline_color(tc);
    },
      [&](fan::graphics::trail_particle_t& s) {
      s.pos = pos;
      s.vel = parent_vel * 0.08f + fan::vec2 {
        fan::random::value(-60.f, 60.f),
        fan::random::value(-60.f, 60.f)
      };
      s.life = s.max_life = lifetime;
      s.base_radius = radius;
      s.render_radius = radius;
      s.render_alpha = 0.8f;
    }
    );
  }
  struct terrain_t {
    struct tile_t {
      fan::str_view_t sprite;
      f32_t chance;
    };

    terrain_t(fan::vec2 position, fan::vec2 size, f32_t tile_size, std::initializer_list<tile_t> tiles);

    void spawn_tile(fan::str_view_t sprite_name, fan::vec2i pos, f32_t tile_size);

    fan::vec2i size;
    std::vector<fan::graphics::sprite_t> tiles;
  };


  namespace systems {
    template <typename registry_t>
    constexpr void render2d(registry_t& reg, fan::graphics::render_view_t* rv = fan::graphics::ctx().orthographic_render_view) {
      if constexpr (registry_t::template bit<fan::ecs::c_rectangle>()) {
        reg.template each<fan::ecs::c_pos, fan::ecs::c_rectangle>([rv](std::uint32_t, auto& pos, auto& rect) {
          fan::graphics::rectangle(fan::vec3(pos.v, rect.depth), rect.size, rect.color, rv);
        });
      }
      if constexpr (registry_t::template bit<fan::ecs::c_line>()) {
        reg.template each<fan::ecs::c_pos, fan::ecs::c_line>([rv](std::uint32_t, auto& pos, auto& line) {
          fan::graphics::line(fan::vec3(pos.v, line.depth), fan::vec3(pos.v + line.offset, line.depth), line.color, line.thickness, rv);
        });
      }
      if constexpr (registry_t::template bit<fan::ecs::c_rectangle_bordered>()) {
        reg.template each<fan::ecs::c_pos, fan::ecs::c_rectangle_bordered>([](std::uint32_t, fan::ecs::c_pos& p, fan::ecs::c_rectangle_bordered& r) {
          fan::graphics::rectangle_bordered(
            fan::vec3(p.v, 2.f), r.size, r.outer_col,
            r.inner_size, r.inner_col
          );
        });
      }
    }
  }

  template <typename registry_t>
  constexpr void emit_radial(registry_t& reg, fan::vec2 pos, fan::color col, int count, fan::vec2 speed_range, fan::vec2 life_range) {
    for (int i = 0; i < count; ++i) {
      f32_t a = fan::random::value(0.f, fan::math::two_pi);
      f32_t s = fan::random::value(speed_range.x, speed_range.y);
      f32_t life = fan::random::value(life_range.x, life_range.y);
      reg.create_with(
        fan::ecs::c_pos{pos},
        fan::ecs::c_vel{fan::vec2::from_angle(a, s)},
        fan::ecs::c_life{life},
        fan::ecs::c_rectangle{fan::vec2(3), col, 6.f}
      );
    }
  }



  // origin_offset shifts the pattern in world units (e.g. tile_size / 2 for cell-centered grids)
  void update_tiling_background(fan::graphics::shape_t& sprite, fan::vec2 tile_size, render_view_t* rv = ctx().orthographic_render_view, fan::vec2 origin_offset = 0);
} // namespace fan::graphics

#endif




//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////



// graphics event wrappers
export namespace fan::event {
  template <typename derived_t>
  struct callback_awaiter : fan::event::condition_awaiter<derived_t> {
    template<typename promise_t>
    void await_suspend(std::coroutine_handle<promise_t> h) {
      auto* callbacks = fan::graphics::ctx().update_callback;
      node = callbacks->NewNodeLast();
      (*callbacks)[node] = [this, h](void*) {
        if (static_cast<const derived_t*>(this)->check_condition()) {
          unlink();
          fan::event::schedule_resume(h);
        }
      };
    }

    void unlink() {
      if (node) {
        fan::graphics::ctx().update_callback->unlrec(node);
        node.sic();
      }
    }

    ~callback_awaiter() {
      unlink();
    }

  private:
    fan::graphics::update_callback_nr_t node;
  };
} // namespace fan::event

#if defined(FAN_2D)

export namespace fan {
  enum class ease_e {
    linear,
    sine,
    pulse,
    ease_in,
    ease_out,
    count
  };

  inline constexpr const char* ease_names[] = {
    "linear",
    "sine",
    "pulse",
    "ease_in",
    "ease_out"
  };

  inline constexpr int ease_count = static_cast<int>(ease_e::count);

  f32_t apply_ease(ease_e easing, f32_t t);

  template <typename T>
  struct transition_t {
    ~transition_t() {
      loop = false;
    }

    fan::event::task_t animate(std::function<void(const T&)> callback) {
      if (on_start) {
        on_start();
      }

      f32_t elapsed = 0.f;

      do {
        while (elapsed < duration) {
          f32_t t = std::fmod((elapsed / duration) + phase_offset, 1.f);
          t = fan::apply_ease(easing, t);
          callback(lerp(from, to, t));
          co_await fan::graphics::co_next_frame();
          elapsed += fan::graphics::get_window().m_delta_time;
        }

        elapsed = 0.f;
        co_await fan::graphics::co_next_frame();
      } while (loop);

      callback(to);

      if (on_end) {
        on_end();
      }
    }

    T from;
    T to;
    f32_t duration;
    f32_t phase_offset = 0.f;
    std::function<T(const T&, const T&, f32_t)> lerp;
    std::function<void()> on_start = {};
    std::function<void()> on_end = {};
    bool loop = false;
    ease_e easing = ease_e::sine;
  };

  template <typename T>
  struct auto_transition_t : transition_t<T> {
    using base_t = transition_t<T>;

    void setup_lerp() {
      if constexpr (requires (T a, T b, f32_t t) { a.lerp(b, t); }) {
        base_t::lerp = [](const T& a, const T& b, f32_t t) { return a.lerp(b, t); };
      }
      else {
        base_t::lerp = [](const T& a, const T& b, f32_t t) { return a + (b - a) * t; };
      }
    }

    void start(
      const T& from,
      const T& to,
      f32_t duration,
      std::function<void(const T&)> cb,
      ease_e easing = ease_e::pulse
    ) {
      if (active) {
        return;
      }
      base_t::from = from;
      base_t::to = to;
      base_t::duration = duration;
      base_t::phase_offset = fan::random::value(0.f, 1.f);
      base_t::loop = true;
      base_t::easing = easing;
      setup_lerp();
      callback = cb;
      task = base_t::animate(callback);
      active = true;
    }

    void start_once(
      const T& from,
      const T& to,
      f32_t duration,
      std::function<void(const T&)> cb
    ) {
      if (active) {
        return;
      }
      base_t::from = from;
      base_t::to = to;
      base_t::duration = duration;
      base_t::phase_offset = 0.f;
      base_t::loop = false;
      base_t::easing = ease_e::linear;
      setup_lerp();
      callback = cb;
      task = base_t::animate(callback);
      active = true;
    }

    void stop(const T& reset_to) {
      if (!active) {
        return;
      }
      task = {};
      callback(reset_to);
      active = false;
    }

    fan::event::task_t animate(std::function<void(const T&)> cb) {
      return base_t::animate(cb);
    }

    fan::event::task_t task;
    std::function<void(const T&)> callback;
    bool active = false;
  };

  using color_transition_t = transition_t<fan::color>;
  using auto_color_transition_t = auto_transition_t<fan::color>;
  using vec2_transition_t = transition_t<fan::vec2>;
  using auto_vec2_transition_t = auto_transition_t<fan::vec2>;

  auto_color_transition_t pulse_red(f32_t duration = 1.f);
  color_transition_t fade_out(f32_t duration);
  vec2_transition_t move_linear(const fan::vec2& from, const fan::vec2& to, f32_t duration);
  vec2_transition_t move_pingpong(const fan::vec2& from, const fan::vec2& to, f32_t duration);
}

export namespace fan::graphics {
  struct animation_frame_awaiter : fan::event::callback_awaiter<animation_frame_awaiter> {
    animation_frame_awaiter(
      fan::graphics::shapes::shape_t* sprite_,
      const std::string& anim_,
      int frame_
    );

    bool check_condition() const;

    fan::graphics::shapes::shape_t* sprite = nullptr;
    std::string animation_name;
    int target_frame = 0;
  };

  fan::event::task_t fade_transition(
    fan::graphics::lighting_t& lighting,
    bool& is_changing_flag,
    const fan::vec3& fadeout_color,
    const fan::vec3& fadein_color,
    std::function<void()> swap_cb
  );

  struct day_cycle_colors_t {
    fan::vec3 day = {0.5f, 0.25f, 0.08f};
    fan::vec3 night = {0.06f, 0.06f, 0.22f};
  };

  fan::vec3 day_cycle_ambient(f32_t time_of_day, const day_cycle_colors_t& colors = {});
  bool day_cycle_is_night(f32_t time_of_day);
}

#endif

#endif

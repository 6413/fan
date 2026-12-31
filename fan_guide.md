module system:
  // impl file does NOT re-import what the interface already imports
  // impl file is part of the same module — inherits all interface imports
  // only import in impl what is NOT in the interface:
  //   fan.graphics.physics_shapes   — physics shape sync, impl only
  //   fan.graphics.gui.settings_menu — settings cast, impl only
  // standard library: import std; not #include <vector> etc.
  // #include only for macros and C / third-party headers; in module files (.ixx / .cpp) inside the global module fragment:
  module;
  #include <fan/utils/utility.h>
  export module my_module; // or module my_module;
  import std;
  import fan;

preprocessor style:
  // #if blocks indent contents 2 spaces at file/namespace scope:
  #if defined(FAN_AUDIO)
    #include <fan/utils/utility.h>
    export import fan.audio;
  #endif
  // inside function bodies, #if contents follow function indentation (no extra indent)

error handling in subsystems:
  // both come from import fan.print.error; (light, no need for fan.print)
  fan::throw_error_impl(const char*)  // plain message
  fan::throw_error(args...)           // joins strings and numbers with spaces, then calls throw_error_impl

subsystem module pattern:
  // new subsystem = fan/graphics/X_subsystem.ixx + X_subsystem_impl.cpp
  // interface exports subsystem struct + re-exports user-facing deps
  // impl has no re-imports (inherits from interface)
  // subsystem owns its data, init()/destroy() handle lifetime
  // #if defined(FAN_FEATURE) guards live inside subsystem, not at call site
  // completed: audio_subsystem, physics_subsystem, input_subsystem

  // OFFSETLESS with nested members:
  auto* loco = OFFSETLESS(self, loco_t, gui.console);
  // recovers loco_t* from fan::console_t* inside gui_state_t

---

fan library (import fan; — github.com/6413/fan):
  // C++23/26 2D framework (Vulkan renderer), use import fan; at top, #includes above it
  // using namespace fan::graphics; is common

BLL (Base Linked List) & Storage:
  // Engine's core high-performance container (similar to sparse set/handle map)
  // node_ref_t (NRI) is a stable handle {index, generation}
  // bll_t holds objects, safe for deletions during iteration
  auto nr = bll.NewNodeLast();
  bll[nr] = my_object;
  bll.unlrec(nr);           // safe removal
  
  // iteration:
  for (auto nr = bll.GetNodeFirst(); nr != bll.dst; nr = nr.Next(&bll)) {
    auto& obj = bll[nr];
  }
  // C++20 range iteration:
  for (auto& [nr, obj] : bll | fan::enumerate) { ... }

stable IDs:
  // do not store pointers or vector indices across frames
  // use bll_t::nr_t (NRI) or int/uint64_t IDs mapped via registry
  // if unit is deleted, NRIs pointing to it become invalid (safe check)
  if (bll.is_valid(target_nri)) { ... }

engine / main loop:
  engine_t engine;                          // or engine_t e([&]{ ... }); for inline loop
  engine.loop([&] { ... });                 // main loop, called every frame
  engine.get_delta_time()                   // f64_t& — returns window.m_delta_time by ref
  engine.time                               // f64_t seconds since start (not delta)
  engine.update_physics(true);              // enable box2d physics
  engine.viewport_get_size()               // fan::vec2, size of default viewport
  engine.viewport_get_size(viewport)       // size of specific viewport

engine properties / lifecycle:
  loco_t::properties_t props;
  props.window_size       = {1280, 720};
  props.window_position   = {0, 0};
  props.samples           = 4;              // MSAA
  props.vsync             = true;
  props.render_shapes_top = false;          // shapes render below GUI when false
  props.post_process_mode = fan::graphics::post_process_mode_e::bloom;
  // no renderer selection — Vulkan is the only backend
  engine_t engine{props};

  props.window_flags = fan::window_t::flags::hidden;  // window never shown (headless runs, tests)
  // the flag taken away: shown with the next frame. window.hide() hides it again, the program draws on
  // Linux: a hidden window gives no picture to the desktop (Wayland forbids it before the window is shown)
  // Wayland: a program can't place its window. On KDE window.take_place_of(process) before showing it puts it where that process' window is
  engine.set_target_fps(60)                 // 0 = unlimited (idle mode)
  engine.set_vsync(bool)
  engine.set_window_name(str)
  engine.set_window_icon(image_t)
  engine.toggle_console()                   // requires FAN_GUI
  engine.should_close()                     // bool
  engine.show_fps = true                    // shows FPS overlay
  engine.allow_docking                      // bool, docking when true or Ctrl held
  engine.get_clear_color()                  // fan::color& background clear color
  engine.get_render_shapes_top()            // bool& shapes render above GUI
  // single_queue, m_pre_draw, m_post_draw, draw_end_cb are push-only vectors
  // no removal API — only push lambdas that capture objects with guaranteed lifetime
  // for removable callbacks use add_update_callback() which returns a handle

loco_t internals:
  // internal access (inside loco_impl.cpp):
  renderer_state.clear_color / renderer_state.lighting / renderer_state.force_line_draw
  renderer_state.render_shapes_top
  gui.console / gui.text_logger / gui.gui_draw_cb
  gui.show_fps / gui.allow_docking / gui.enable_overlay / gui.settings_menu / gui.render_settings_menu
  timing.vsync / timing.shape_draw_timer / timing.frame_timer
  timing.target_frame_time / timing.accumulated_time
  input.input_action

  // user-facing API (gloco()->...):
  gloco()->get_clear_color()                // fan::color&
  gloco()->get_lighting()                   // fan::graphics::lighting_t&
  gloco()->get_render_shapes_top()          // bool&
  gloco()->get_vsync()                      // bool&
  gloco()->get_delta_time()                 // f64_t& (window.m_delta_time)
  gloco()->get_console()                    // fan::console_t&
  gloco()->get_input_action()               // fan::window::input_action_t&
  gloco()->get_show_fps()                   // bool&
  gloco()->get_allow_docking()              // bool&
  gloco()->get_enable_overlay()             // bool&
  gloco()->get_settings_menu()              // fan::graphics::gui::settings_menu_t*&
  gloco()->get_render_settings_menu()       // bool&
  gloco()->get_physics_context()            // fan::physics::context_t&

  // subsystem inits:
  audio.init() / audio.destroy()
  physics.set_enabled(flag)
  input.init(window)

  // ctx() pointer updates in bind_global_context():
  ctx.lighting     = &renderer_state.lighting;
  // ctx.input_action = &input.input_action is set separately, during engine init
  ctx.console      = &gui.console;          // FAN_GUI
  ctx.text_logger  = &gui.text_logger;      // FAN_GUI

pile (stage system):
  get_delta_time()                     // use this for dt, not a manual clock
  pile.viewport_get_size()                  // matches world coordinate space
  open()   // called on stage load and on restart — always reinitialize all state here
  close()  // called on stage unload — shape_t destructors handle GPU cleanup automatically
  
  // stage commands:
  pile.stage_open<level1_t>(data_ptr)
  pile.stage_close<level1_t>()
  pile.stage_restart<level1_t>()
  pile.stage_change<level1_t, level2_t>(data_ptr) // crossfades to next stage

  // full pile/level structure:
  struct my_pile_t : engine_t, fan::frame_task_t<my_pile_t> {
    struct level1_t : fan::stage_t<level1_t> {
      void open(void*) { /* init level */ }
      void close() { /* cleanup — shape_t destructors handle GPU */ }
      void update() { /* per-frame logic */ }
    };
    my_pile_t() { stage_open<level1_t>(); }
    void update() { if (is_key_clicked(fan::key_r)) stage_restart<level1_t>(); }
  } pile;
  int main() { pile.loop(); }

world coords:
  // origin (0,0) is top-left, x right, y down
  // world coords are 0 to viewport_size (not -vp/2 to +vp/2)
  // bottom of screen is vs.y, no -s/2 offset needed
  // camera_set_position offset: cam_pos - vs / 2.f to center on a point
  // use viewport_get_size() not window::get_size() for world-space calculations
  // use screen_to_world() when converting mouse position to world coords

render_view_t (usually not needed, default exists):
  fan::graphics::render_view_t rv;
  rv.create();                              // allocates camera + viewport
  rv.set(ortho_x, ortho_y, vp_pos, vp_size, window_size)
  rv.remove()                              // free resources
  // most shapes accept .render_view = &view or omit for default
  fan::graphics::get_orthographic_render_view()  // default 2D view
  fan::graphics::get_perspective_render_view()   // default 3D view
  fan::graphics::camera_set_position(view.camera, pos)

  fan::graphics::add_render_view()
  fan::graphics::add_render_view(ortho_x, ortho_y, vp_pos, vp_size)
  fan::graphics::viewport_set(pos, size)
  fan::graphics::viewport_set(nr, pos, size)
  fan::graphics::viewport_get_size(nr)     // fan::vec2
  fan::graphics::inside(render_view, screen_pos)         // bool
  fan::graphics::is_mouse_inside(render_view)            // bool
  fan::graphics::screen_to_world(screen_pos, render_view)  // fan::vec2
  fan::graphics::world_to_screen(pos, render_view)         // fan::vec2

shapes (all use designated init syntax):
  fan::graphics::rectangle_t r{{
    .position = fan::vec3(x, y, z),   // z = depth layer
    .size     = fan::vec2(w, h),      // half-size
    .color    = fan::colors::red,
    .render_view = &view,             // optional, omit for default
    .blending = true,                 // for transparency
  }};
  // same pattern: circle_t, sprite_t, line_t, capsule_t, light_t, gradient_t, shadow_t

  // short-form constructors (no designated init needed):
  sprite_t(position, size, image)
  sprite_t(position, size, fan::color)
  sprite_t(position, size, {color, color, ...})           // gradient from color list
  sprite_t(position, size, vector<uint8_t> data, vec2ui tex_size)
  rectangle_t(position, size, color)
  circle_t(position, radius, color)
  line_t(src, dst, color, thickness)
  unlit_sprite_t(...)                // same overloads as sprite_t, no lighting applied

  shape.set_position(fan::vec3(...))
  shape.get_position()               // fan::vec3
  shape.set_size(fan::vec2(...))     
  shape.get_size()                   // fan::vec2
  shape.set_color(fan::color(...))
  shape.set_angle(fan::vec3(0, 0, radians))
  // every 2D shape, polygon_t included, turns by +angle: the same way as vec2::from_angle and box2d

  polygon_t vertex builders (draw_mode = primitive_topology_t::triangles, local space):
    fan::graphics::polygon_fill(outline, center_color, rim_color)   // star-shaped outline
    fan::graphics::polygon_band(inner, outer, inner_color, outer_color)  // same point counts, e.g. rings
    fan::graphics::outline_at_radius(outline, r), circle_outline(r, segments)
    fan::graphics::gear_outline(teeth, module, internal)  // profile from fan::math::gear_tooth, pitch r = module*teeth/2
    fan::graphics::append_triangle(v, a, b, c, ca, cb, cc), append_disk(v, center, r, color, segments = 16)
    fan::graphics::append_ring_sector(v, r0, r1, a0, a1, color, segments = 8)  // e.g. spokes cut out of a wheel
    fan::graphics::triangles_polygon(vertices, fan::vec3 position)  // polygon_t for any of the above, triangle list, no culling
  gear shape: fan::graphics::gear_t a{{ .position = fan::vec3(400, 300, 0), .teeth = 20, .module = 8 }}, b{{ .teeth = 12 }};
    b.mesh_with(a, direction_radians);  // placed next to a, teeth interleaved, turns the other way at a.teeth/b.teeth
    each frame: a.drive(t); b.drive(t);  // one shared t turns the whole train; physics teeth: body.add_gear(teeth, module, ...)
  immediate (one frame, like fan::graphics::line): fan::graphics::arc_arrow(center3, radius, a0, a1, color, thickness, head)
  text over a world point: gui::text(str, { .pos = fan::graphics::world_to_screen(world), .overlay = true })

  angles: fan::math::wrap_angle -> [0, 2pi), normalize_angle -> [-pi, pi], angle_difference(from, to) shortest signed turn
  fan::graphics::shape_t             // type-erased handle, holds any shape

  // VERIFIED — polygon_t is UNTEXTURED: fan::graphics::vertex_t (used by
  // polygon_t::properties_t.vertices) is {fan::vec3 position; fan::color color;} only —
  // no uv/tc field, no .image member on polygon_t::properties_t. For a mesh made of
  // many cells that needs a texture (tile atlas etc.), polygon_t cannot do it; use one
  // sprite_t per cell (has .tc_position/.tc_size for atlas frame selection) or extend
  // the engine's vertex_t. Don't assume polygon_t can be textured by analogy with
  // sprite_t/rectangle_t.

  // VERIFIED — canonical properties_t field declaration order (designated
  // initializers must be listed in this order or it won't compile / silently
  // reorders if you get it wrong — always check the header, don't guess):
  //   fan::graphics::sprite_t (user-facing, sprite_properties_t in graphics.ixx):
  //             render_view, position, size, angle, color, rotation_point, image,
  //             tc_position, tc_size, images, parallax_factor, blending, flags, ...
  //   fan::graphics::light_t (light_properties_t): render_view, position,
  //             parallax_factor, size, rotation_point, color, ...
  //   fan::graphics::shapes::sprite_t::properties_t (engine-internal): position,
  //             parallax_factor, size, rotation_point, color, angle, flags,
  //             tc_position, tc_size, seed, texture_pack_unique_id, sprite_sheet_data, image
  //   rectangle_t: position, size, color, outline_color, angle
  //   (most shapes end with #include <fan/graphics/base_props.inl>, which appends:
  //   visible, camera, viewport, draw_mode, vertex_count, blending — in that order.
  //   VERIFIED: camera/viewport there default through
  //   get_orthographic_render_view()/ctx().orthographic_render_view, which is also
  //   null pre-engine — so this is a third distinct field hitting the same
  //   global-init-order hazard above; virtually any shape's default properties_t
  //   is unsafe to materialize before engine_t exists, not just position.)

shape_t lifetime:
  // default-constructed shape_t is invalid — operator bool returns false, safe to check
  // moved-from shape_t is invalid (NRI set to sentinel) — do not call methods
  // copying shape_t creates a full new GPU-side shape — not free, avoid in hot loops
  // calling get_position/get_size/any method on invalid shape_t crashes in iic()
  // sprite_t inherits shape_t — same rules apply
  if (!shape) { /* invalid */ }  // safe validity check
  // erase_if on vector<unit_t> destroys sprite_t destructors which may corrupt renderer batch
  // use stable IDs instead of vector indices for cross-frame references
  // dead units: mark dead=true, set_color({0,0,0,0}) at death site, skip in update, clear on restart

shaper / rendering:
  // shapes with identical render state (same texture, camera, viewport) batch into one draw call
  // mixing cameras/viewports/textures across many shapes = many draw calls — minimize state changes
  set_static()   // opts into culling system — use for non-moving shapes
  set_dynamic()  // forces per-frame GPU upload — use for moving shapes

shape_from_json / shapes_from_json:
  // results ARE cached internally after first call — safe to call every open()
  // cache is keyed by path string — same path = same cached GPU shapes copied
  // json path is relative to executable, not source file

immediate draw helpers (no variable needed, auto-managed lifetime):
  fan::graphics::rectangle(position, size, color)
  fan::graphics::sprite(position, size, image)
  fan::graphics::circle(position, radius, color)
  fan::graphics::line(src, dst, color, thickness)
  // these return shape_t& into an internal immediate_render_list — do not store the reference

sprite_t / sprite sheets:
  // sprite_t is a shape_t with sprite sheet support — all shape_t methods apply
  play_sprite_sheet("name")         // loops continuously
  play_sprite_sheet_once("name")    // plays once then stops
  is_sprite_sheet_finished()        // returns true once per completion — poll every frame
  set_random_sprite_sheet_frame()   // stagger spawned units so they don't animate in sync
  // sprite sheet names must match names defined in the JSON exactly

  // load every frame image from a directory as one sheet:
  fan::graphics::sprite_sheet_t sheet = fan::graphics::create_sprite_sheet_frames(
    "walk", "images/character/walk",  // name, folder (images sorted by filename)
    12,                                // fps
    true,                              // loop
    ".png"                             // extension filter
  );
  sprite.add_sprite_sheet(sheet);           // register, then:
  sprite.play_sprite_sheet("walk");         // plays the sheet by name
  // set_random_sprite_sheet_frame() staggers spawned units so they don't animate in sync

  // or build a sheet from explicit frame images:
  sprite_sheet_t s{"run", 15, {img0, img1, img2}};
  sprite.add_sprite_sheet(s);         // then play_sprite_sheet("run")

  // character2d_t JSON can define generic animation states without hardcoded animation names:
  // "animation_states": [{
  //   "name": "airborne", "animation": "jump", "condition": "airborne",
  //   "frames": [0, 1, 2, 3, 4, 5, 6], "playback": "hold"
  // }, {
  //   "name": "landing", "animation": "jump", "condition": "landed",
  //   "frames": [7], "fps": 12, "playback": "once"
  // }]
  // frames refer to source animation frame indices. Conditions: always, airborne,
  // landed, grounded, moving, idle, rising, falling. Playback: continuous, loop,
  // hold, hold_last, once. Call character2d_t::update_animations() each frame.

particles:
  // CPU pool: fixed slots of shape + your own sim data, free-list, no allocation after ctor
  fan::graphics::particle_pool_t<circle_t, my_sim_t, 256> pool;   // <shape, sim_data, slots>
  pool.spawn([&](auto& shape) { shape.set_position(p); shape.set_radius(4.f); },   // shape init
             [&](my_sim_t& sim) { sim.velocity = v; sim.life = 1.f; });            // sim init
  pool.update_and_cull(dt, [&](auto& particle, f32_t dt) -> bool {   // return false = recycle slot
    /* particle.shape, plus your sim fields */
    return true;
  });
  fan::graphics::shape_pool_t<circle_t, 256> shapes;   // acquire()/release(i)/operator[] only
  fan::graphics::emit_radial(pool, pos, count, speed_min, speed_max, [&](auto& pool, vec2 pos, vec2 vel){ ... });
  // GPU particles (particles_t shape, json-loadable):
  fan::graphics::gpu_particle_system_t<> gps;
  gps.spawn([&](auto& props) { props.position = ...; });   // or gps.spawn_from_json(path, pos)
  gps.spawn_explosion(pos, color, count, image) / gps.spawn_fire(pos, count, image)
  gps.update(dt)                       // erases finished emitters
  fan::graphics::trail_t trail;          // see trail_t section below

move_towards:
  // signature: move_towards(target, speed, image_orientation)
  // image_orientation only flips the image, it does not limit movement: x = 1 if the art faces right, -1 if it faces left
  // image_orientation.y is ignored (no vertical flip)
  // horizontal only: pass the sprite's own y as the target's y
  sprite.move_towards(fan::vec2(target_pos.x, sprite.get_position().y), speed, fan::vec2(-1.f, 1.f));

shader_shape_t:
  // sprite with custom GLSL shader
  fan::graphics::shader_shape_t s{{
    .position = ..., .size = ..., .shader = my_shader, .image = img
  }};
  fan::graphics::shader_update_fragment(shape_type, fragment_glsl_string)  // hot-reload

  // create a custom shader from vertex/fragment files:
  auto my_shader = fan::graphics::shader_create(
    "shaders/vulkan/2D/effects/my.vert", "",
    "shaders/vulkan/2D/effects/my.frag", ""
  );  // empty code = load from the file path
  // do NOT pass {} as code — str_view_t{} is a nullptr view (UB). use "".

custom shader uniforms (reflected automatically):
  // declare one uniform block at set 0, binding 3 — the engine reflects it
  // (names, types, offsets) from the compiled SPIR-V at load time:
  layout(set = 0, binding = 3) uniform u_t {
    float u_pixel_size;        // 1200          -> default value
    vec3  u_col_cloud;         // color 1.0 1.0 1.0  -> color editor + default
    float u_scale_sparse;      // 2.0 min 0 max 10 step 0.1  -> clamped/snapped slider
  } u;

  // comment conventions (read from the shader source):
  //   // <numbers>          default value(s) for the uniform
  //   // color <r g b>      renders as a color editor (vec3/vec4 only)
  //   // min X max Y step Z slider clamp + snap (floats)

  // auto GUI panel for any shader (drags + color pickers, per reflected uniform):
  gui::shader_uniforms(my_shader);          // call inside engine.loop
  gui::shader_uniforms(my_shader, "My Title");  // optional window title

  // read/write uniforms from code:
  auto& sd = fan::graphics::shader_get_data(my_shader);
  for (auto& u : sd.uniforms) {
    // u.name, u.type, u.offset, u.size, u.array_size, u.is_color
    // values live in sd.uniform_blob (std::vector<uint8_t>), uploaded each frame
  }

  // custom shaders need a vertex with the FULL push constant block (48 bytes),
  // otherwise the shader link misbehaves. copy shaders/vulkan/2D/effects/sky.vert
  // (or clouds.vert) as a starting point — do not reuse the 8-byte
  // shaders/vulkan/2D/objects/shader_shape.vert with a custom fragment.

shader GUI value persistence:
  // console commands (F3 console):
  save_gui_values [shader_name]   // writes reflected uniform values to gui_values.json
  load_gui_values [shader_name]   // re-applies from gui_values.json
  // omitted name = all shaders. values auto-restore on next boot when a shader
  // window is opened (gui::shader_uniforms), overriding the shader's defaults.

camera helpers:
  fan::graphics::camera_set_target(camera, target, move_speed)  // smooth follow
  fan::graphics::camera_look_at(target, move_speed)             // default camera
  // move_speed == 0 teleports instantly, >0 lerps at speed * delta_time
  engine.camera_set_center(engine.orthographic_render_view.camera, fan::vec3(p, 0))  // p in the middle of the view
  engine.camera_set_zoom(engine.orthographic_render_view.camera, 2.5f)  // pixel-art zoom
  engine.get_mouse_position(engine.orthographic_render_view)  // mouse in world coords
  engine.camera_move_to(shape)          // snap camera to shape position
  engine.camera_move_to_smooth(shape)   // lerp camera toward shape
  engine.camera_set_target(target, speed)
  // camera_set_target / camera_look_at must be called ONCE — not inside engine.loop.
  // each call pushes a new frame update; repeated calls leak since there's no RAII cleanup.
  engine.screen_to_ndc(screen_pos)      // fan::vec2
  engine.ndc_to_screen(ndc_pos)         // fan::vec2
  engine.convert_mouse_to_ndc()         // fan::vec2
  engine.convert_mouse_to_ray(proj, view)  // fan::ray3_t, uses perspective camera

culling:
  // culling is enabled by default, shapes auto-register via set_static()
  // set_static() is the default — every shape is static+culled unless set_dynamic() is called
  engine.set_culling_enabled(bool)
  engine.set_cull_padding(fan::vec2)    // expand culling frustum
  engine.rebuild_static_culling()       // call after bulk static shape changes
  engine.get_culling_stats(visible, culled)  // uint32_t& each
  engine.visualize_culling()            // draws frustum outline for debug

loading screen (name, bar, text; the page's own one while it downloads looks the same):
  engine.draw_loading("My game", "Loading pictures", 0.3f);   // draws one picture and returns, call it between the parts of loading
  texture_pack.open_compiled("pack.ftp", [](f32_t part) { gloco()->draw_loading("My game", "Loading pictures", part * 0.7f); });
  // only draws: no events, physics, stages or update callbacks run in it. Nothing to close, the first frame replaces it

debug helpers:
  fan::graphics::aabb(min, max, thickness)
  fan::graphics::aabb(shape, depth, color, thickness)

update / draw callbacks:
  auto handle = engine.add_update_callback([](void*){ /* runs every frame */ });
  engine.remove_update_callback(handle);
  engine.add_update_callback_front(cb)     // runs before user cb
  engine.single_queue.push_back([&]{ ... });   // single-shot, runs once next frame
  engine.m_pre_draw.push_back([&]{ ... });
  engine.m_post_draw.push_back([&]{ ... });
  engine.draw_end_cb.push_back([&]{ ... });

  auto nr = fan::graphics::get_gui_draw_cbs().NewNodeLast();
  fan::graphics::get_gui_draw_cbs()[nr] = [&]() { /* persistent per-frame GUI */ };
  // remove: fan::graphics::get_gui_draw_cbs().unlrec(nr);

  auto nr = fan::graphics::ctx().update_callback->NewNodeLast();
  (*fan::graphics::ctx().update_callback)[nr] = [](void*) { /* persistent per-frame logic */ };
  // remove: fan::graphics::ctx().update_callback->unlrec(nr);

physics (box2d wrapper, enable with engine.update_physics(true)):
  fan::physics::entity_t body = engine.get_physics_context().create_box(pos, half_size, angle, body_type, shape_props);
  engine.get_physics_context().create_rectangle(...)
  engine.get_physics_context().create_circle(pos, radius, angle, body_type, shape_props)
  engine.get_physics_context().create_sensor_rectangle(pos, half_size)
  fan::physics::create_sensor_rectangle(pos, half_size)  // free function version

  body_type: fan::physics::body_type_e::static_body / dynamic_body / kinematic_body

  bodies with several shapes (pixels, local to the body):
    auto b = engine.get_physics_context().create_body(pos, body_type_e::kinematic_body, angle);
    b.add_circle(center, radius, props); b.add_box(center, half_size, angle, props);
    b.add_polygon(points, props);              // convex, max 8 points (hull)
    b.add_gear(teeth, module, internal, fill_center, props);  // one polygon per tooth (+ root circle)
    b.add_ring(inner_r, outer_r, segments, props);
    b.get_physics_angle() / b.set_physics_transform(pos, radians)
    b.move_kinematic(pos, radians)   // from a physics step callback: velocity reaching the pose in one step
  // note: props.friction defaults to 0, pass {.friction = 0.6f} for things that should grip

  shape_properties_t:
    {.fixed_rotation = true, .is_sensor = true, .friction = 0.f,
     .filter = {.categoryBits = 0x1, .maskBits = 0x2}}

  entity methods:
    body.get_position()                // fan::vec2, pixel coords
    body.set_physics_position(pos)
    body.get_linear_velocity()         // fan::vec2
    body.set_linear_velocity(v)
    body.apply_linear_impulse_center(v)
    body.apply_force_center(v)
    body.set_gravity_scale(f32_t)
    engine.get_physics_context().set_gravity(fan::vec2)   // pixels/s^2, like every fan physics value: default is 9.8 m/s^2 = (0, 9.8f * fan::physics::length_units_per_meter), not (0, 9.8f)
    shape_id_t.set_tangent_speed(f32_t)   // conveyor belt: pixels/s along the surface, also shape_properties_t.tangent_speed
    body.set_mass(f32_t)
    body.set_restitution(f32_t)
    body.set_friction(f32_t)
    body.get_aabb()                    // fan::physics::aabb_t {min, max}
    body.destroy() / body.is_valid()

  sensors:
    fan::physics::is_on_sensor(body, sensor)  // bool, poll each physics step
    // sensor must be static, test body dynamic with matching filter

  physics step callback (RAII):
    fan::physics::step_callback_nr_t cb = fan::physics::add_physics_step_callback([&]() { ... });

  combined visual+physics shapes (auto-sync position):
    fan::graphics::physics::rectangle_t
    fan::graphics::physics::circle_t
    fan::graphics::physics::capsule_t
    fan::graphics::physics::sprite_t         // fuses a textured sprite + its Box2D body
    fan::graphics::physics::character2d_t  // full character controller

  // physics::sprite_t (fan/graphics/physics_shapes.ixx):
  // inherits base_shape_t : shape_t, fan::physics::entity_t — one object owns BOTH the
  // GPU-side sprite and the physics body, so per-tile terrain (each solid cell needs a
  // static collider) can skip a separate fan::physics::entity_t collider vector entirely.
  // .body_type defaults to static_body — set explicitly for dynamic tiles/props.
  // TRADEOFF vs hand-rolled greedy-merged-rect colliders: one physics::sprite_t per cell
  // means one Box2D static body per solid cell, not one merged rect per contiguous run —
  // far more bodies for dense terrain. Fine for moderate cell counts; for very dense/large
  // worlds the merged-rect-collider + separate polygon/sprite-mesh approach still wins on
  // body count, at the cost of losing fused sprite+body ownership (extra bookkeeping).

  // physics sprite (body + image):
  fan::graphics::physics::sprite_t ps
  ps.open(parent_body, {
    .position = fan::vec3(x, y, z), .size = fan::vec2(w, h),
    .image = {"path.png", image_presets::pixel_art()}
  }, [](physics::sprite_t& s) { /* on interact */ })
  // trigger (sensor that fires callback on contact):
  trigger_t trigger
  trigger.open(parent_body, { .position = ..., .size = ..., .image = ... },
    [](physics::sprite_t& s) { /* pickup/door/etc logic */ })
  // character controller shorthand:
  physics::character2d_t body = physics::character_capsule({
    .center0 = {0.f, -24.f}, .center1 = {0.f, 24.f}, .radius = 12
  })
  body.enable_default_movement(300.f, 32.f)   // speed, jump_force

  collision filtering:
    static constexpr uint64_t category_a = 0x1;
    static constexpr uint64_t category_b = 0x2;
    // body a: {.categoryBits = category_a, .maskBits = category_b}
    // body b: {.categoryBits = category_b, .maskBits = category_a}

  // ECS + physics: sync entity positions from bodies each frame
  registry.each([&](uint32_t id, c_pos& p, c_phys& phys) {
    p.v = phys.body.get_position()
  })

  // moving platforms:
  fan::graphics::physics::elevator_t elevator;
  elevator.init(sprite, start_pos, end_pos, duration_s);  // visual + path + travel time
  elevator.create_trigger_sensor();
  elevator.create_elevator_box();                 // side walls
  elevator.on_start_cb / elevator.on_end_cb       // std::function<void()>
  elevator.update(player_body);                   // call each frame, sensor_triggerer starts it
  elevator.destroy();

fan::spatial (import fan; includes it):
  // three structs, templated on id_t (use int for unit IDs)
  spatial::static_grid_t<id_t>     // non-moving objects (terrain, bases)
  spatial::dynamic_grid_t<id_t>    // moving objects (units, projectiles)
  spatial::registry_t<id_t>        // tracks membership + cached AABBs

  // init (cell_size ~2× largest object radius; grid_size * cell_size covers world)
  spatial::static_grid_init(static_grid,  world_min, cell_size, grid_size);
  spatial::dynamic_grid_init(dynamic_grid, world_min, cell_size, grid_size);
  spatial::reset(static_grid, dynamic_grid, registry);   // full clear on restart

  // register or update an object (static or dynamic)
  spatial::upsert_object(registry, static_grid, dynamic_grid,
    id, aabb, spatial::movement_static or spatial::movement_dynamic);

  // remove object and clean internal tables
  spatial::remove_object(registry, static_grid, dynamic_grid, id);

  // queries
  spatial::query_radius(dynamic_grid, center, radius, [](id_t id){ ... });
  spatial::query_aabb(dynamic_grid, aabb, [](id_t id){ ... });
  spatial::query_nearest(dynamic_grid, center, radius,
    [](id_t id){ return predicate; });

  // area query (static + dynamic)
  spatial::query_area(static_grid, dynamic_grid, view_min, view_max,
    [](id_t id){ ... });

  // or use the wrapper that owns all three (init/reset/upsert/remove/query_*):
  spatial::world_t<int> world;
  world.init(world_min, cell_size, grid_size);
  world.upsert(id, aabb, spatial::movement_dynamic);
  world.remove(id);
  world.query_radius(center, r, [](int id){ ... });          // exact circle-vs-aabb test
  world.query_point(p, [](int id){ ... });
  auto nearest = world.query_nearest(center, r, [](int id){ return true; });  // std::optional<id_t>
 		
pathfinding (import fan.pathfind; — included via import fan;):
  fan::pathfind::generator gen;
  gen.set_world_size(world_size)                   // fan::vec2i in cells
  gen.set_diagonal_movement(bool)                  // allow diagonal movement
  gen.add_collision(fan::vec2i{x, y})              // mark cell as wall
  gen.remove_collision(fan::vec2i{x, y})
  gen.clear_collisions()
  fan::pathfind::coordinate_list path = gen.find_path(src, dst)
  // returns empty vector if no path found
  // coordinate_list = std::vector<fan::vec2i>
  // tilemap integration:
  tilemap.add_wall(cell, gen)                      // mark tilemap tile as wall
  tilemap.remove_wall(cell, gen)
  auto path = tilemap.find_path(src, dst, gen, heuristic, allow_diagonal)
  // heuristic: fan::pathfind::heuristic::manhattan / euclidean / octagonal

unit/game patterns:
  // locked target IDs: store target_enemy_id as stable int ID, not vector index
  // find_unit_idx(id) linear scan — fine for <100 units, use unordered_map for more
  // separation_force: push units apart with radius-based repulsion, apply as 0.3x nudge to target
  // pending_units vector: defer spawn to end of frame to avoid mid-loop invalidation
  // fighting state: use is_sprite_sheet_finished() to gate damage application

gui (fan::graphics::gui:: or via using):
  #define gui fan::graphics::gui  // common shorthand or using namespace fan::graphics; using outside library

  // windows:
  gui::fullscreen_window("##id")            // RAII fullscreen window (returns gui::window), accepts input
  gui::centered_window("##id", size)        // RAII window centered on screen
  gui::hud hud("id")                        // RAII struct: fullscreen overlay, ignores input — not for interactive panels
  gui::hud_interactive hi("id", transparency)  // RAII struct: fullscreen overlay that accepts input
  gui::hud_interactive_custom hc("id", transparency)
  // hud() sets window_flags_no_inputs — buttons inside hud() won't fire
  // use hud_interactive() or a plain window() with no_title_bar flags for interactive overlays
  gui::begin("Title") / gui::end()
  gui::begin_child("id", size) / gui::end_child()
  gui::set_next_window_pos(pos) / gui::set_next_window_size(size)
  gui::set_next_window_bg_alpha(0.f)
  gui::push_style_var(gui::style_var_window_border_size, 0.f) / gui::pop_style_var()

  // layout:
  gui::same_line() / gui::new_line()
  gui::separator() / gui::spacing(px) / gui::dummy(size)
  gui::indent(f32_t) / gui::unindent(f32_t)
  gui::set_cursor_pos(pos) / gui::get_cursor_pos()
  gui::set_cursor_screen_pos(pos) / gui::get_cursor_screen_pos()
  gui::get_content_region_avail()           // fan::vec2
  gui::get_window_size() / gui::get_window_pos()  // fan::vec2
  gui::fill_width() / gui::fill_width_except("btn_label")
  gui::set_next_item_width(f32_t)
  gui::get_style().WindowPadding / .ItemSpacing / .CellPadding / .FramePadding  // PascalCase members
  gui::set_gamepad_navigation(true)        // a gamepad moves through the gui (d-pad/left stick, A, B, L1/R1 windows, right stick scrolls). Turn it
                                           // off again when the menu closes, the game needs the buttons. The settings menu does it by itself
  gui::set_default_style()                  // the look every program starts with (called by the engine): change get_style() after engine_t
    // gui colors are linear light: a gray that should look like v on screen is pow(v, 2.2f). Shapes and the clear color too:
    // fan::color::to_linear(fan::color::from_rgb(0x12161f)), without it they come out pale
    // Ctrl + / - / 0 changes the text size in every program (settings_menu_t); spacing grows with it (gui::set_scaling_style). Give items a width in
    // gui::get_font_size() * n, not pixels, or their text gets cut off
    // windows with window_flags_no_title_bar stay square unless you push style_var_window_rounding yourself
  gui::col_window_bg / gui::style_var_cell_padding                               // enums snake_case

  // text:
  gui::text("str") / gui::text(color, "str")      // variadic, args are joined with spaces
  gui::text(text_style_t{...}, args...) / gui::text_outlined(str_or_style, ...)
  gui::text_wrapped(str, style) / gui::text_disabled(str)
  gui::text_box(str, size, text_color, bg_color)
  gui::text_box_at("str", pos, size, text_color, bg_color)
  gui::calc_text_size(str)                  // fan::vec2, useful for manual centering

  // font:
  gui::font_scope_t fs(48.f)               // push font size for scope, pops on destruction
    // available sizes: 4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,28,32,36,48,60,72
  gui::push_font(font) / gui::pop_font()
  gui::get_font(size, gui::font::bold)      // font::regular (default) / bold / mono
  gui::get_font_size()                      // current font size
  gui::get_text_line_height()               // same value as get_font_size()

  // buttons:
  gui::button("label") / gui::button("label", size)   // returns bool
  gui::button_fill("label")                            // full width button
  gui::button_grid({"a","b",...}, cols, size, cb, font_size)
  gui::button_row({"a","b",...}, size, font_size, cb)
  gui::calc_button_width("label")           // f32_t
  gui::invisible_button("id", size)
  gui::begin_disabled() / gui::end_disabled()

  // game ui helpers:
  gui::healthbar(int value, int max, size, fill, bg)
  gui::healthbar_labeled(label, value, max, size, label_color, fill, bg)
  gui::disabled_button_row(labels*, enabled*, count, size, on_click)
  gui::disabled_button_row(span<const str_view_t>, span<const bool>, size, on_click)

  // inputs:
  gui::input_text("##id", &std::string)
  gui::input_text_multiline("##id", &str, size, flags)
  gui::input_int("label", &int)
  gui::input_float("label", &f32_t)
  gui::drag("label", &value)               // works for any numeric type
  gui::drag("label", &value, speed, min, max)
  gui::checkbox("label", &bool)
  gui::color_edit4("##id", &fan::color)
  gui::combo("##id", &int_index, names, count)      // const char* const names[]
  gui::combo("##id", &int_index, count, [](int i) -> const char* { return "label"; })
  gui::selectable("label", selected, flags, size)

  // images:
  gui::image(texture, size)
  gui::image_button("id", img, size)

  // tables:
  gui::begin_table("id", cols, flags) / gui::end_table()
  gui::table_next_row() / gui::table_next_column()
  gui::table_setup_column("label", flags)
  gui::collapsing_header("label", nullptr, flags)

  // popups:
  gui::begin_popup_modal(id) / gui::end_popup() / gui::open_popup(id) / gui::close_current_popup()
  gui::begin_popup("id") / gui::end_popup()

  // query:
  gui::is_item_hovered() / gui::is_item_active() / gui::is_item_clicked()
  gui::is_window_hovered() / gui::is_window_focused()
  gui::want_io()                            // true if gui is consuming input
  gui::set_keyboard_focus_here()
  gui::default_logger()                    // log_dispatcher_t for console output

gui gameplay (inventory / hotbar / drag-drop):
  // requires #define FAN_GUI
  using namespace fan::graphics::gui
  inventory_t inv{cols, rows};          // grid-based inventory
  inv.set_slot(pos, item);              // place item at col,row
  inv.get_slot(pos)                     // returns slot data
  inv.on_click = [&](fan::vec2i pos, mouse_button btn) { ... }
  inv.on_drop = [&](fan::vec2i from, fan::vec2i to) { ... }
  inv.render()                          // call each frame in GUI context
  hotbar_t bar{num_slots};              // horizontal item bar
  bar.set_slot(index, item)
  bar.get_selected()                    // currently selected index
  bar.render()
  drag_drop_t dd
  dd.begin(source_id, data_ptr)         // start drag
  dd.target(target_id, [&](void* data) { ... })  // drop target callback
  dd.end()
  equipment_t equip{slot_names...}
  equip.set_slot("head", item)
  equip.render()

  // str_view_t notes:
  // str_view_t accepts const std::string& safely
  // temporary std::string not allowed — store dynamically built labels as named variables
  // str_view_t inherits std::string_view — has_subscript_and_size concept must use is_base_of_v:
  //   && (!std::is_base_of_v<std::string_view, std::remove_cvref_t<T>>)
  // otherwise str_view_t prints character by character with spaces in format_args

input:
  fan::window::is_key_clicked(fan::key_*)
  fan::window::is_key_down(fan::key_*)
  fan::window::is_key_released(fan::key_*)
  fan::window::is_mouse_clicked()           // left by default
  fan::window::is_mouse_clicked(fan::mouse_right)
  fan::window::is_mouse_down()
  fan::window::is_mouse_released()
  fan::window::get_mouse_drag()             // fan::vec2 drag delta
  fan::window::get_char_pressed()           // uint32_t, 0 if none
  fan::window::get_size()                   // fan::vec2 window size
  fan::window::get_input_vector()           // fan::vec2 WASD/arrow normalized
  fan::window::get_input_vector("Forward", "Back", "Left", "Right")
  fan::window::is_gamepad_button_down(key)
  fan::window::get_current_gamepad_axis(key)  // fan::vec2
  fan::window::get_mouse_position()         // raw screen space

  // named actions:
  fan::window::add_input_action({fan::key_a, fan::key_left}, "Move Left")
  fan::window::is_input_clicked("Move Left")
  fan::window::is_input_down("Move Left")
  fan::window::is_input_released("Move Left")
  fan::window::exists("Move Left")          // bool

  // predefined action names (use instead of raw strings):
  fan::actions::move_forward / move_back / move_left / move_right / move_up
  fan::actions::light_attack / block_attack
  fan::actions::toggle_settings / toggle_console
  fan::actions::toggle_debug_physics / recompile_shaders

  // mouse / world position:
  fan::graphics::get_mouse_position()                           // screen space
  fan::graphics::get_mouse_position(render_view)                // world space for that view

global init order (graphics objects — crash source):
  // any object that touches the GL/Vulkan context or ctx().window (image_t, shape_t,
  // sprite_t, rectangle_t, circle_t, polygon_t, render_view_t, etc.) must NOT be
  // constructed with a REAL (non-default) initializer as a global/namespace-scope
  // variable. dynamic initializers for globals run before main(), before engine_t
  // exists — ctx().window / ctx().image_list / ctx().camera_list etc. are all still
  // nullptr at that point (ctx() itself is a Meyer's singleton, safe to call anytime;
  // it's the members inside it that aren't populated yet). Constructing anything that
  // dereferences those members crashes with an access violation reading near 0x0
  // inside the image/shape constructor.
  //
  // VERIFIED: image_t's own no-arg default constructor (image_t()) is SAFE at global
  // scope — it only copies ctx().default_texture (a default-constructed, zeroed
  // image_nr_t pre-engine, not a null deref). It's the constructors that take a path,
  // color, or explicit properties that crash, because those call into
  // ctx()->image_load_path_props(...) etc., which dereference ctx().window /
  // ctx().image_list. Same logic applies to shape properties_t default member
  // initializers — e.g. sprite_t::properties_t::position defaults to
  // ctx().window->get_size()/2, which dereferences a null ctx().window if a sprite_t
  // with real properties is constructed at global scope, even with otherwise-trivial
  // values.
  //
  // WRONG:
  fan::graphics::image_t tile_atlas{"tiles.webp", image_presets::pixel_art()};  // crash at startup
  // RIGHT — declare empty (default ctor only), assign after engine_t is constructed:
  fan::graphics::image_t tile_atlas;
  int main() {
    fan::graphics::engine_t engine;
    tile_atlas = fan::graphics::image_t{"tiles.webp", image_presets::pixel_art()};
  }
  // same rule for any shape_t-derived global (sprite_t, rectangle_t, polygon_t, ...):
  // default-construct at namespace scope, assign/construct for real inside main() or
  // inside a callback that runs after the loop starts. Containers of shapes
  // (std::vector<sprite_t>, std::unordered_map<K, sprite_t>) are fine to declare
  // empty at global scope — only the individual element construction must wait.

  // TEARDOWN ORDER — the same rule applies in reverse at shutdown, and is easy to miss:
  // engine_t (loco_t) is almost always a LOCAL variable inside main() ("engine_t
  // engine;"), so it is destroyed when main() returns — BEFORE any namespace-scope
  // globals are destroyed (globals are torn down after main() returns, in reverse
  // declaration order). VERIFIED: loco_t::~loco_t() calls destroy(), which tears down
  // the image list, camera list, and render context. A global image_t/sprite_t/
  // container-of-shapes whose destructor runs after that (i.e. any global still
  // holding GPU-side shapes when main() exits) will have its destructor touch an
  // already-destroyed ctx(). In practice this mostly matters for globals that outlive
  // engine's scope; keep graphics-owning globals's *lifetime* bounded by main() where
  // possible — e.g. wrap world state in a struct constructed inside main() after
  // engine_t, instead of namespace-scope containers, if you're not certain they'll be
  // emptied before engine goes out of scope. Emptying a container of shapes it's
  // in main() before engine_t goes out of scope (or declaring it after engine_t inside
  // main so it's destroyed first, per reverse construction order) sidesteps this.

  // THREAD SAFETY — NOT VERIFIED. Guide does not currently know whether shape/image
  // construction (sprite_t{...}, image_t{...}, etc.) is safe to call off the main
  // thread (e.g. from fan::event::thread_create or an async task). Treat as
  // main-thread-only until confirmed; do not construct shapes/images from worker
  // threads without checking the Vulkan context (fan/graphics/vulkan) for
  // thread affinity first.

images:
  // RAII wrapper (preferred over raw image_nr_t):
  fan::graphics::image_t img{"path.png"};
  fan::graphics::image_t img{"path.png", image_presets::pixel_art()};
  fan::graphics::image_t img{fan::colors::red};
  fan::graphics::image_t img{info};
  fan::graphics::image_t img{colors*, vec2ui size};
  fan::graphics::image_t img{span<const fan::color>, vec2ui size};  // pixel art preset auto
  fan::graphics::image_t img{vec2 size, channels, props};           // blank texture
  img.valid()                    // bool — check before use
  img.get_size()                 // fan::vec2
  img.get_path()                 // std::string
  img.reload(path)               // hot-reload from disk
  img.update(data, channels)     // push new pixel data to GPU
  img.get_pixel_data(format)     // std::vector<uint8_t> — reads back from GPU
  img.unload()
  img.get_handle()               // uint64_t, raw texture handle

  // free functions:
  fan::graphics::image_load(path)
  fan::graphics::image_load(path, props)
  fan::graphics::image_load(colors*, vec2ui size)
  fan::graphics::image_load(span<const fan::color>, size)
  fan::graphics::image_load(image::info_t, props)
  fan::graphics::image_load_pixel_art(path)
  fan::graphics::image_load_smooth(path)
  fan::graphics::image_create(fan::color)
  fan::graphics::image_unload(nr)
  fan::graphics::is_image_valid(nr)        // bool
  engine.image_load("path.webp")
  engine.image_reload(img, info, props)
  engine.create_noise_image(size, seed)
  engine.create_noise_image(size, precomputed_data)

  // pixel art from text rows, one char per pixel (graphics.ixx):
  static const char* const rows[] = { ".kk.", "kyyk", ".kk." };
  fan::graphics::text_palette_t pal{ {'k', fan::colors::black}, {'y', fan::colors::yellow} };  // others transparent
  fan::graphics::image_t img = fan::graphics::image_from_text(rows, pal, /*flip_x*/ false, /*width, 0 = longest row*/ 0);
  // last argument: Scale2x passes, each doubles the resolution with smoothed diagonals (2 = 4x), same display size
  fan::graphics::image_t sharp = fan::graphics::image_from_text(rows, pal, false, 0, 2);
  std::vector<fan::color> big = fan::graphics::scale2x(pixels, w, h);  // the same upscale for any color buffer

  // CPU pixel buffer shown as one pixel-art sprite (falling sand, minimaps, procedural textures):
  fan::graphics::pixel_canvas_t canvas;
  canvas.open(fan::vec2ui(w, h), center_vec3, half_size_vec2);  // after engine_t exists
  canvas.set(x, y, 0xRRGGBB);  canvas.upload();                  // upload once per frame
  canvas.sprite.set_visible(false);

  // presets:
  fan::graphics::image_presets::pixel_art()         // nearest filter, clamp_to_border
  fan::graphics::image_presets::pixel_art_repeat()  // nearest filter, repeat
  fan::graphics::image_presets::smooth()            // linear filter, clamp_to_border
  fan::graphics::image_presets::mipmapped()         // linear_mipmap_linear

texture packs:
  // pre-compile sprite sheets into .ftp binary for fast loading
  texture_pack.open_compiled("pack.ftp")  // call once at startup
  texture_pack.open_compiled("pack.ftp", [](f32_t part) { /* 0 to 1, after each big picture */ });
  // images referenced in tilemaps/JSON refer to texture pack by name

lighting:
  fan::graphics::get_lighting().ambient              // fan::vec3, current ambient light
  fan::graphics::get_lighting().set_target(vec3, duration_s)  // smooth transition
  fan::graphics::get_lighting().is_near_target()     // bool

  // point light attached to a physics body:
  light_t light{body, radius, fan::colors::white}
  // auto-follows body position each frame

post-processing / screen effects:
  // one call, every field optional:
  gloco()->set_settings({                 // designated init: keep the declaration order
    .clear_color = fan::colors::black,
    .mode = fan::graphics::post_process_mode_e::bloom,
    .bloom_strength = 0.0445f, .bloom_threshold = 1.f, .bloom_knee = 0.1f,
    .bloom_tint = fan::vec3(1), .bloom_filter_radius = 0.1f,
    .gamma = 1.f, .exposure = 1.f, .contrast = 1.f
  });
  // raw pointers (get_*_ptr): bloom_strength / threshold / knee / filter_radius /
  //   smooth_rate / luma_scale / adaptation_blend / tint, gamma, exposure, contrast
  *gloco()->get_bloom_threshold_ptr() = 0.8f
  // blur mode: props.blur_amount / blur_filter_radius / blur_focus_* in loco_t::properties_t
  // shadows: gloco()->shadow_add_caster(&shape) / shadow_add_light(pos, radius, color) /
  //   shadow_set_darkness(f32_t) / shadow_clear_casters() / shadow_clear_lights()

window (fan::window_t):
  window.set_size(fan::vec2i)
  window.set_position(fan::vec2)             // move window, clamps to title bar on Windows
  window.set_display_mode(int)               // windowed/borderless/fullscreen, use mode:: enum
  window.get_size()                          // fan::vec2i
  window.get_position()                      // fan::vec2
  window.get_current_monitor()               // GLFWmonitor* of monitor window is mostly on
  window.get_current_monitor_resolution()    // fan::vec2
  window.get_primary_monitor_resolution()    // fan::vec2
  window.display_mode                        // current mode
  window.set_display_mode(mode::windowed)    // from borderless/fullscreen: restores the saved position and size
                                             // already windowed: recenters, so skip the call then
  fan::window_t::mode                        // not_set = 0, windowed = 1, borderless = 2, fullscreen = 3
  fan::resolutions[i].size / .label          // predefined list, fan::resolutions.size() entries

settings / config restore order:
  // correct order to restore window state on startup:
  // 1. set_size first (before set_display_mode for windowed)
  // 2. set_display_mode (skip if already windowed to avoid recenter)
  // 3. set_position last (overrides whatever set_display_mode did)
  // register resize/move callbacks AFTER restoring — avoids saving bogus positions during init
  // move callback fires with restore position (not snapped position) on Windows snap
  // set_position now clamps y to title bar minimum internally — no need to handle in settings

file io (import fan.io.file;):
  // Namespace shortcut or absolute paths: fan::io::file::
  // Functions accept path_t template concept (std::string_view, std::string, std::filesystem::path)
  
  // Checking existence, sizes, and metadata:
  fan::io::file::exists("path.dat");                // bool
  fan::io::file::file_size("path.dat");             // std::uint64_t, returns 0 if missing
  fan::io::file::extension("folder/file.png");      // returns ".png"
  fan::io::file::strip_extension("file.png");       // returns "file"
  fan::io::file::rename("old.txt", "new.txt");      // bool
  fan::io::file::get_exe_path();                    // std::string path to executable folder
  
  // Relative path helpers:
  fan::io::file::relative_path(path, base);         // std::filesystem::path relative to base
  fan::io::file::find_relative_path("file.json");   // std::filesystem::path, runs multi-directory fallback lookups
  
  // Read workflows (return true on failure, false on success):
  std::string content;
  bool fail = fan::io::file::read("path.txt", &content);
  
  // Read overloads:
  std::string data = fan::io::file::read("path.txt", &success_bool);
  bool fail_bytes  = fan::io::file::read_bytes("path.bin", buffer_ptr, byte_size);
  std::vector<std::string> lines = fan::io::file::read_line("path.txt"); // throws if missing
  
  // Template type vector reads:
  std::vector<std::uint32_t> data = fan::io::file::read<std::uint32_t>("path.bin");
  
  // Write workflows (return true on success, false on failure):
  // fs_mode modes: std::ios_base::binary, std::ios_base::app, std::ios_base::trunc
  bool ok = fan::io::file::write("path.txt", data_string, mode);
  bool written = fan::io::file::try_write("path.txt", data_string, mode); // skips if file exists
  
  // Classic fstream wrapper state:
  fan::io::file::fstream fs("path.dat");
  fs.open("path.dat");
  fs.read(&content_str);
  fs.write(&content_str);
  
  // Serializer stream functions (uses old-school file_t* under the hood):
  fan::io::file::file_t* f;
  fan::io::file::open(&f, "path.dat", props);
  fan::io::file::write_to_file(f, my_string_or_vector_or_pod);
  fan::io::file::close(f);

async / coroutines:
  fan::event::task_t              // fire-and-forget, starts immediately (suspend_never)
  fan::event::run_t               // same type as task_t
  fan::event::wait_t              // starts suspended, must be co_await'd
  fan::event::waitv_t<T>          // coroutine returning T, starts suspended
  fan::event::runv_t<T>           // coroutine returning T, starts immediately

  fan::event::task_t my_coro() { co_await fan::graphics::co_next_frame(); }
  auto task = my_coro();          // starts immediately, self-managing lifetime

  task.valid()                    // bool — coroutine still running
  task.request_stop()             // sets cancelled flag, coroutine exits at next co_await
  task.join()                     // block until done (sync, avoid on main thread)
  task.stop_and_join() / task.destroy()
  // assigning a new task_t to an existing one cancels the old one automatically

  // cancellation inside coroutine:
  // co_await checks cancelled flag on every suspension point automatically
  co_await fan::graphics::co_next_frame();
  co_await fan::co_sleep(1000);   // throws task_cancelled_exception if cancelled

  co_await fan::event::timer_t(ms);             // suspend for duration
  fan::event::after(ms, []{ ... });             // call lambda once after delay
  fan::event::every(ms, []{ return false; });   // repeat until lambda returns true
  fan::event::when_all(task1, task2, ...);      // wait for all tasks to complete
  fan::event::sleep(ms);                        // BLOCKING sleep — avoid on main thread
  fan::event::now();                            // uint64_t nanoseconds, millisecond resolution
  fan::event::thread_create([&] { ... })

  // signal between coroutines:
  fan::event::signal_awaitable_t<int> sig;
  sig.signal(42);
  int val = co_await sig;
  // void version: sig.signal(); co_await sig;
  // Coroutines capturing `this` or references will dangle if the owner is destroyed while suspended.
  // Always store task_t inside the owning struct so it auto-cancels on destruction.

async file I/O:
  auto content = co_await fan::io::file::async_read(path);          // std::string
  co_await fan::io::file::async_write(path, data);
  co_await fan::io::file::async_read_cb(path, [](std::string chunk){ ... });
  auto size = co_await fan::io::file::async_size(path);             // intptr_t

  fan::io::file::async_read_t reader;
  co_await reader.open(path);  auto chunk = co_await reader.read();  co_await reader.close();

  fan::io::file::async_write_t writer;
  co_await writer.open(path);  co_await writer.write(data);  co_await writer.close();

  // low-level:
  int fd = co_await fan::io::file::async_open(path, fan::fs_in);
  co_await fan::io::file::async_close(fd);
  // file open flags: fan::fs_in / fs_out / fs_app / fan::fs_o_rdwr etc.

  fan::event::fs_watcher_t watcher{path};
  watcher.start([](const std::string& filename, int events) {
    // events: fan::fs_change or fan::fs_rename
  });
  watcher.stop();

  fan::io::async_directory_iterator_t it;
  it.sort_alphabetically = true;
  fan::io::async_directory_iterate(&it, path);
  // it.callback = [](const std::filesystem::directory_entry& e) -> fan::event::task_t { ... };
  it.stop();

process spawning:
  auto result = co_await fan::process::run_async(args_vector, log_dispatcher);
  result.ok()  // bool

networking (import fan.network;):
  // TCP server (VERIFIED): one coroutine per client; tcp_listen and tcp_server_listen both bind the port
  fan::event::task_t listen_task = fan::network::tcp_server_listen({ .port = 7777 },
    [&](fan::network::tcp_t& client) -> fan::event::task_t {
      std::vector<char> msg;                     // buffer_t = std::vector<char>
      fan::network::message_t m;
      while ((m = co_await client.read())) {     // framed messages, may arrive in pieces
        msg.insert(msg.end(), m.buffer.begin(), m.buffer.end());
        if (!m.done || msg.empty()) continue;
        /* handle msg */ msg.clear();
      }
      // loop ends on disconnect
      // shorter: co_await client.read_messages([](const fan::network::buffer_t& msg) { ... });
    });
  // binary packets:
  fan::network::packet_writer_t w; w.put(std::uint8_t(1)).put(pos_x).put_rle(bytes, n); c.write(w.data);
  fan::network::packet_reader_t r(msg); auto t = r.get<std::uint8_t>(); r.get_rle(dst, n);
  if (!r.ok) { /* packet was short or malformed */ }
  // TCP client:
  fan::network::tcp_t c;
  co_await c.connect("127.0.0.1", 7777);       // throws std::exception on failure
  c.write(buffer);                             // framed; safe without co_await (fire and forget)
  co_await c.write(buffer);                    // or wait until sent
  client.broadcast([](const fan::network::tcp_t& other) { ... });  // every other client of a server
  // HTTP client (namespace fan::network::http, needs libcurl build):
  auto res = co_await fan::network::http::get(url);       // std::expected<response_t, std::string>
  if (res) { res->... } else { res.error(); }
  co_await fan::network::http::post(url, body_string, headers);
  fan::network::http::client_t api{"https://host"};       // base_url + config
  co_await api.get("/path") / api.post("/path", fan::json) / api.put(...) / api.delete_(...)
  // server side: http::server_t with router: server.post("/pattern", handler)
  // UDP:
  fan::network::udp_send_t sender
  sender.send(ip, port, data)
  fan::network::udp_recv_t receiver
  receiver.bind(port, [](std::span<const std::uint8_t> data) { ... })

shader:
  fan::graphics::read_shader("path/to/shader.glsl")  // reads file relative to source location
  fan::graphics::shader_update_fragment(shape_type, glsl_string)  // hot-reload fragment
  engine.shader_recompile_all()             // recompiles all shaders from disk
  // Ctrl+Shift+R triggers this automatically via input action

timers:
  fan::time::timer t{(uint64_t)8e9, true};  // bool operator, finished when true
  fan::time::seconds_timer(f32_t)
  fan::time::millis_timer(f32_t)
  t.restart() / t.millis() / t.seconds() / t.duration_seconds()
  fan::time::interval_t iv{seconds};        // dt-based, use for per-frame intervals
  if (iv.tick(dt)) { /* fires every interval */ }
  fan::time::fixed_step_t clock{0.01, 6};   // fixed timestep: step seconds, max steps per frame
  for (int n = clock.advance(dt); n > 0; --n) { /* run one fixed step */ }
  // if more than max_steps are owed the backlog is dropped (no spiral of death)
  // every<>() — same-line aliasing risk within same file, put calls on separate lines

random:
  fan::random::value(min, max)              // f32_t, int, etc.
  fan::random::value_f32(min, max)
  fan::random::value_i64(min, max)
  fan::random::color() / fan::random::bright_color()
  fan::random::vec2(min, max)

math / vectors:
  fan::vec2, fan::vec3, fan::vec4           // .x .y .z .w
  fan::vec2(scalar)                         // broadcasts
  v.normalize() / v.length() / v.dot(v2) / v.cross(v2) / v.perpendicular()
  v.grid_round(n) / v.grid_floor(n, offset)  // snap to grid (scalar or per-axis)
  v.min() / v.max() / v.clamp(lo, hi) / v.floor() / v.ceil() / v.round() / v.abs() / v.fmod(m)
  v.offset_x(f) / v.offset_y(f)             // returns copy with x/y offset (vec3: offset_z)
  v.in_range(lo, hi)                        // all components lo <= v <= hi
  v.approach(target, step)                  // move toward target, no overshoot
  v1 >= v2 / v1 <= v2 / v1 == v2            // ALL components must satisfy (not lexicographic)
  fan::vec2i key; std::unordered_map<fan::vec2i, T> m;   // std::hash exists for every vector type
  // grid / direction helpers on vec2:
  a.direction_to(b)                         // normalized (b - a)
  v.dir_index()                             // 4-way: 0 right, 1 down, 2 left, 3 up
  fan::vec2::dir4(i)                        // unit vector for dir index (i & 3); works for vec2i too
  lo.iterate_to(hi, [&](int x, int y){ })   // inclusive rect walk; lo.rect(hi, fn) skips if lo > hi
  a.is_collinear(b) / a.get_corner(b)       // axis-aligned wire routing helpers
  fan::math::pi / fan::math::two_pi / fan::math::sgn(x)
  fan::color::hsv(h, s, v) / fan::color::hsl(h, s, l)
  fan::color::from_rgb(0xRRGGBB) / fan::color::from_rgba(0xRRGGBBAA)
  // literals (using namespace fan::color_literals;):
  0xRRGGBB_rgb / 0xRRGGBBAA_rgba / _argb / _abgr / _bgra / 255_gray / "h,s,l"_hsl / "h,s,v"_hsv
  constexpr fan::color c = 0x1aa2ca_rgb;     // usable in constexpr / static inline constexpr tables
  color.get_rgba() / get_abgr() / get_argb() / get_bgra()   // pack to uint32 (channels are rounded)
  (0x0b3a4a_rgb).get_abgr()                  // parenthesize: "0x..._rgb.get_abgr" lexes as one pp-number
  fan::colors::red / ::green / ::blue / ::white / ::black / ::transparent
  color.set_alpha(f32_t)                    // returns copy

json / save games:
  fan::json j; j.get_if("key", value); j.set("key", value);
  fan::json::load_struct(path, struct_with_json_read)
  fan::json::save_struct(path, struct_with_json_write)
  // implement json_read(fan::json&) and json_write(fan::json&) on struct
  struct game_state_t {
    int level = 1
    fan::vec2 player_pos
    void json_read(fan::json& j) { j.get_if("level", level); j.get_if("pos", player_pos); }
    void json_write(fan::json& j) { j.set("level", level); j.set("pos", player_pos); }
  }
  game_state_t state
  fan::json::load_struct("save.json", state)      // loads into state via json_read
  fan::json::save_struct("save.json", state)      // writes state via json_write
  // manual JSON:
  fan::json j = fan::json::load("data.json")
  j["nested"]["key"]                               // operator chaining
  j.get("arr")[0]                                  // array access

file / path:
  fan::io::file::read(path, &str)           // bool
  fan::io::file::exists(path)
  fan::path::join(dir, file)

printing:
  fan::print(args...)                       // space separated, newline
  fan::printcl(args...)                     // prints to console
  fan::printcl_err(args...)                 // error highlight
  fan::print_throttled(args...)             // rate-limited
  fan::print_error("msg")

misc:
  fan::enumerate(container)                 // yields [index, value]
  fan::get_hash("string")                   // constexpr hash
  fan::get_key_name(key)
  fan::format_number(f64_t)                 // trims trailing zeros
  fan::throw_error("msg")
  fan::to_string(value, precision)
  fan::join_keys(keys_vec, separator)
  fan::auto_color_transition_t
    .start(from, to, duration_s, cb)
    .start_once(...) / .on_end = []{...}
  fan::noise_t                              // fractal noise
    .seed .frequency .gain .lacunarity .octaves
    .apply() / .generate_data(size)         // returns std::vector<uint8_t>
  // native dialogs (import fan.file_dialog; included by import fan;):
  fan::file_dialog::open_file("png,jpg", [](std::string path){ ... }, [](){ /* dismissed */ });
  fan::file_dialog::open_files(filter, cb) / save_file(filter, cb) / open_folder(cb)
  auto path = co_await fan::file_dialog::co_open_file(filter);   // std::optional<std::string>
  co_await fan::file_dialog::co_open_files(filter) / co_open_folder()
tiling background (checkerboard / grid texture that follows the camera):
  fan::graphics::update_tiling_background(sprite, tile_size, render_view, origin_offset);
  // sets position, size, tc_position, tc_size each call — call every frame.
  // texture position is wrapped (fmod) so it stays precise far from the origin.
  // origin_offset shifts the pattern in world units: tile_size / 2.f when cells are
  // centered on grid points. tile_size = one tile; the texture holds 2x2 tiles (checker).

interactive_camera_t:
  fan::graphics::interactive_camera_t icam
  icam.create(camera, viewport, zoom, angle)
  icam.pan_with_middle_mouse = true               // middle-click drag to pan
  icam.reset_view()                               // snap to default view
  icam.set_position(pos)                          // move camera to world pos
  icam.ignore_input = true                        // disable user input control
  auto [vmin, vmax] = icam.get_visible_bounds();  // visible world rect from viewport size, zoom, camera center
  // cell range for culling: ((vmin / tile).floor() - 1) .. ((vmax / tile).ceil() + 1)
  fan::graphics::world_window_t ww;               // render_view + interactive_camera_t; ww.update() each frame, pass ww as render_view*
  // usage: call icam.update() each frame before drawing

tilemap_t:
  fan::graphics::tilemap_t map{tile_size, color, area, offset, render_view};
  map.to_grid(world_pos)                    // fan::vec2i
  map.get_tile(cell)                        // shape_t&
  map.set_tile_color(cell, color)
  map.set_tile_image(cell, image)
  map[fan::vec2i{x,y}]                      // shape_t&
  map.in_bounds(cell)                       // bool
  map.highlight(shape, color)              // works for circle_t and line_t shapes

tilemap_instance_t (level editor format):
  // loads .fte files from the tilemap editor, supports physics collisions + markers
  tilemap_instance_t map(renderer, "level.fte", {
    .position = fan::vec2(0, 0),
    .size = fan::vec2i(16, 9) * 5.f,  // tiles wide * tall, multiplied by tile display size
    .build_collisions = true           // auto-creates Box2D colliders from collision layer
  });
  map.setup_view(player_body, interactive_camera, zoom)
  map.update(player_position)           // call each frame, updates viewport
  // editor-placed markers (keys, doors, spawns, triggers):
  map.iterate_marks({
    {"key", [&](auto& m) {
      key.open(player.body, {
        .position = m.position, .size = 32.f,
        .image = {"images/key.webp", image_presets::pixel_art()}
      }, [](physics::sprite_t& s) { s.erase(); });
    }},
    {"door", [&](auto& m) {
      door.open(player.body, { .position = ..., .size = ... },
        [&](physics::sprite_t& s) { /* on interact */ });
    }},
  });

transitions / easing:
  fan::auto_color_transition_t t;
  t.start(from, to, duration_s, cb)
  t.start_once(...) / t.on_end = []{...}
  fan::pulse_red(duration)                  // white <-> red loop
  fan::fade_out(duration)                   // white -> transparent
  fan::move_linear(from, to, duration)
  fan::move_pingpong(from, to, duration)
  fan::ease_e::linear / sine / pulse / ease_in / ease_out
  fan::apply_ease(ease_e, t)                // f32_t in, f32_t out

trail_t:
  fan::graphics::trail_t trail;
  trail.color     = fan::colors::white;
  trail.thickness = 4.f;
  trail.set_point(position, drift_intensity)  // call each frame with current pos
  // auto-fades, auto-cleans old segments

console commands (built-in, FAN_GUI — F3 in-game):
  set_vsync [0/1]              set_target_fps [n]
  set_clear_color [{r,g,b,a}]  set_lighting_ambient [{r,g,b}]
  debug_memory [0/1]           dump_dbg  dump_times
  save_gui_values [shader]     load_gui_values [shader]   // persist/restore shader GUI values
  rectangle {x,y,z} {w,h} {r,g,b,a}   // adds static shape
  remove_shape [id]
  echo [args]  print [args]  alias  clear  help [command]  list  quit
  // gamma/bloom etc. are set via set_settings() / the settings menu, not console commands

performance monitoring (FAN_GUI):
  engine.show_fps = true        // shows FPS counter top-right
  // full perf window shows frame/shape/GUI draw times with plot
  // debug_memory shows heap allocation plot with stack trace (requires C++23)


audio (requires #define FAN_AUDIO):
  fan::audio::sound_t sound{"path.ogg"};
  sound.play() / sound.stop() / sound.set_volume(f32_t) / sound.set_pitch(f32_t)
  sound.is_playing()
  
  
ecs (fan::ecs_t, import fan.ecs):
  // standard components: c_pos, c_vel, c_hp {current, max}, c_life {timer}, c_cost
  using registry_t = fan::ecs_t<c_pos, c_vel, c_hp, tag_enemy>;
  registry_t registry;

  // entity lifecycle:
  uint32_t id = registry.create();
  uint32_t id = registry.create_with(c_pos{{0, 0}}, c_vel{{1, 0}}, tag_enemy{});
  registry.destroy(id);
  registry.clear();
  registry.on_destroy_hooks.push_back([](uint32_t id) { ... });

  // component access:
  registry.add<c_hp>(id, 10, 10);
  registry.remove<c_hp>(id);
  registry.has<c_pos, c_vel>(id)            // bool
  registry.get<c_pos>(id).v                 // fan::vec2&

  // iteration (auto-deduces requested components from lambda args):
  registry.each([&](uint32_t id, c_pos& p, tag_enemy&) { ... });
  registry.each([&](c_pos& p, c_vel& v) { ... });  // id is optional
  registry.each_breakable([&](c_pos& p) { return false; }); // returns false to break

  // queries & conditional destruction:
  registry.any<tag_enemy>()                 // bool
  registry.destroy_if([&](c_pos& p) { return p.v.x < 0; });
  registry.destroy_dead<c_pos>([&](c_pos& p) { ... }); // destroys if c_hp.current <= 0
  registry.destroy_at<tag_enemy>(pos, [&]{ ... });     // exact fan::vec2 match

  // built-in systems (fan::ecs::systems):
  fan::ecs::systems::apply_drag<c_vel, tag_particle>(registry, 0.95f);
  fan::ecs::systems::kinematics<c_pos, c_vel>(registry, dt);
  fan::ecs::systems::lifetimes<c_life>(registry, dt);

---

io & files:
  // getting file names without string parsing:
  std::filesystem::path("path/to/file.ext").stem().string() // returns "file"
  std::filesystem::path("path/to/file.ext").filename().string() // returns "file.ext"
  
  // fan utilities (import fan.io.file / fan.io.directory)
  fan::io::file::strip_extension(path)                      // removes .ext
  fan::io::exclude_path(path)                               // removes directory

---

new visual studio project (game outside the fan folder):
  // defines: copy a config that has FAN_SHADERC (gears.vcxproj "Release|x64" does NOT have it), or see
  //   "without shaderc" below. It also needs shaderc_combined_mt.lib when linking
  // include dirs: C:\libs\fan\third_party\fan\include first (BLL, BCOL, BVEC, WITCH), then the usual ones
  //   never add a folder that has an old copy of fan in it, <fan/...> picks up the old headers
  //   ("memory_profile_malloc_cb is not a member of fan")
  // sources: every fan .ixx/.cpp, and fan/nativefiledialog/nfd_common.c (else unresolved NFDi_* symbols)
  // next to the exe / working directory: copy shaders/, fonts/ and audio/*.sac from fan
  // delete the old .pdb when debug info is off, crash stacks show wrong names with it
  // the first start compiles shaders into .shader_cache/, later starts reuse them

without shaderc (a release, the exe is about 2.7 MB smaller; ECPS does this):
  // leave out FAN_SHADERC and shaderc_combined_mt.lib (xmake: --FAN_SHADERC=n), run  bash shaders/compile.sh  before the build (xmake does it itself)
  //   it needs glslc, makes x.frag.spv next to each 2D shader and shaders/spirv.txt, only for changed ones (0.2 s when none)
  //   ship the whole shaders folder: the sources are still read (names and defaults of uniforms, the checksum)
  // fan compares the source's checksum with spirv.txt: changed or missing = an error in the log and that shape is not
  //   drawn, no crash. After an edit run compile.sh again
  // not there without shaderc: shaders from strings, live editing, your own shader files, 3D (ray_tracing) shaders
  // the .spv are the same bytes as what shaderc makes at run time, as long as the flags in compile.sh and compile_file match
  // .shader_cache/ is only used with shaderc

replace fan's own sprite / light shader:
  auto nr = gloco()->shader_get_nr(fan::graphics::shape_type_t::sprite);
  gloco()->shader_set_vertex(nr, "my/sprite.vert", vertex_code);     // code as string, path names the cache file
  gloco()->shader_set_fragment(nr, "my/sprite.frag", fragment_code);
  gloco()->shader_compile(nr);                                       // every sprite uses it from now on

BCOL with current fan vectors:
  #define normalized normalize
  #define tangential_reflect reflect_tangent
  #include <BCOL/BCOL.h>
  #undef tangential_reflect
  #undef normalized

## Good gui practices

`examples/graphics/gui/good_gui.cpp` is a whole small program that does all of this. Start a new window from it.

Look:
- Keep the default style. Change single values of `gui::get_style()` after `engine_t`, not the whole look, so all programs stay alike.
- Colours are linear light: `gui::screen_color(0xrrggbb)` for gui colours as they look on screen, `fan::color::to_linear(...)` for shapes.
- Use a widget fan has before drawing one: `primary_button`, `danger_button`, `begin_dialog` + `dialog_buttons`, `notify`, `empty_state`, `search_field`, `settings_heading`, `settings_line`, `key_caps`, `fit_title`, `title`.

Sizes:
- Give widths as `gui::get_font_size() * n`, never as pixels: Ctrl + and - change the text size, and text is cut off in a fixed box. Measure words with `calc_text_size` / `calc_button_width`.
- Everything in a small window ends at the same right edge: one `width` for the dropdown and the slider, two buttons share it as `(width - ItemSpacing.x) / 2`.
- With `window_flags_always_auto_resize` the widest item sets the width. If that is a changing number the window jiggles: make an item of fixed width the widest.
- Check it in a small window and with large text. Put panels under each other when there is no room beside each other.

Words and numbers:
- Names dim at the left (`text_disabled`), values in one column (`same_line(font * n)`). Numbers in a table end at the right.
- Show a unit and only the digits that matter: `"%d min"`, not `45.00`. Round or slow down numbers that change every frame.
- Say it in plain words. Buttons name what they do: "Add task", "Delete", not "OK".
- `fit_title` for names that can be long, and the whole name in a tooltip.
- Two buttons in a narrow panel: measure the second with `calc_text_size(label, nullptr, true)` and call `same_line` only when it fits, else it is cut off.

What it does:
- One filled button (`primary_button`) for the main thing, the others plain. Red only for what can't be taken back, and ask first with a dialog that names what will be lost.
- What can't be used now stays in its place, `begin_disabled`, with the reason in a tooltip (`is_item_hovered(hovered_flags_allow_when_disabled)`).
- An empty list says why and what to do about it (`empty_state`). After an action say that it worked (`notify`).
- Show what matters. A picture with everything in it (every wire of a network, every ghost) is a smudge: draw the strongest few and fade changes in.

Code:
- Data apart from drawing: the gui reads and changes a plain struct that knows nothing about it.
- `push_id(id)` around the rows of a list, with an id that stays when the list changes. Two items with the same label in one window otherwise share clicks. `"##name"` is an id that isn't shown.
- Don't remove from a list while drawing it: remember the wish, do it after.
- `open_dialog` and `begin_dialog` must be called in the same window. From a child window only set a bool.
- `end_child()` always, `end_table()` / `end_dialog()` only when the begin was true.
- Keys and mouse for the world only when the gui does not use them: `gui::want_io()`, `gui::is_any_popup_open()`.

## Pitfalls found while porting a game

- Replacing a built-in shader (`shader_set_vertex/fragment`, `shader_compile`) is not enough on Vulkan: the shape's pipeline keeps the old one. Close and reopen `g_shapes->shaper.GetShapeTypes(type).renderer.vk.pipeline` with its own `properties`.
- `shape_t(json)` only sets the name of a texture pack sprite; call `load_tp` on it to get the picture.
- `parallax_factor` in a shape's json is a vec2, a plain number throws.
- A full-window gui menu with `window_flags_no_bring_to_front_on_focus` can end up behind other full-window layers: it is drawn but gets no clicks.

## Tests (`FAN_TEST`)

A test plays the program like a person would, in a hidden window: it presses keys, clicks gui items by their text, looks at the picture and checks the program's own variables. Header `fan/test/test.h`, example `examples/tests/fan_tests.cpp`. Everything is behind the define `FAN_TEST`; without it the tests are still compiled but make no code. `main()` needs no change.

```cpp
import fan;
#include <fan/test/test.h>   // needs <coroutine> included before import std

FAN_TEST_CASE("drive and refuel") {
  co_await t.hold(fan::key_d, 60);     // frames; 60 = one second of the game
  co_await t.press(fan::key_e);
  co_await t.click("Purchase");        // gui item by its text, waits until it is drawn
  co_await t.until([] { return ship.fuel > 9; });
  t.check(ship.money < 100, "paid");
  co_await t.screenshot("fuel");       // fan_tests/fuel.webp
}
```

What `t` can do. Everything marked `co_await` lets frames pass, the others act at once. Positions are parts of the window: 0,0 top left, 1,1 bottom right.

```cpp
// time
co_await t.frames(30);                         // let 30 frames pass
co_await t.until([] { return done; }, 600);    // until it is true, the test ends as failed after 600 frames (the default)

// keys and mouse buttons
co_await t.press(fan::key_e);                  // down for 2 frames
co_await t.hold(fan::key_d, 60);
t.key_down(fan::key_left_control);             // stays down until key_up, for Ctrl + N
co_await t.press(fan::key_n);
t.key_up(fan::key_left_control);
co_await t.text("hello");                      // typed into the field that was clicked, UTF-8

// mouse
t.mouse_move({0.5f, 0.5f});                    // comes with the next frame
t.mouse_move_by({40, 0});                      // pixels, also for a game that holds the mouse
co_await t.click(fan::vec2(0.5f, 0.5f));
co_await t.hold_mouse(fan::vec2(0.5f, 0.5f), 60);
co_await t.scroll(-1);                         // notches

// gui items by the text on them
co_await t.click("Purchase");                  // waits up to 300 frames for it. Not there: the failure lists what is
co_await t.hold_mouse("Charge", 60);
t.check(!t.sees("Purchase"));                  // drawn in the last frames

// checks
t.check(fuel == 1, std::to_string(fuel));      // failed: reported, the test goes on. The text is shown with it
t.require(ship != nullptr, "no ship");         // failed: the test ends here

// the picture
co_await t.look();                             // takes the next frame, pixel() and the counts below read it
fan::color c = t.pixel({0.5f, 0.5f});
t.check(t.pixels_unlike(c) > 100, "nothing is drawn");
t.pixels_where([](const fan::color& p) { return p.g > 0.2f && p.r < 0.1f; });
co_await t.screenshot("shop");                 // look(), and saved as fan_tests/shop.webp
```

- The test reaches the program through globals: give it a pointer to the program's state (`g_demo` in `double_pendulum.cpp`), set in `main()`.
- Gui items are found by their label, with or without its `##` part. `click("name")` finds `"name##1"` too. With several of the same text it takes the highest one, then the leftmost. An item without visible text is found by its whole id: `t.click("##search")`. Plain `gui::text` is not an item: neither `click` nor `sees` finds it, check the variable instead.
- An item outside the window (in a list that has to be scrolled) can't be clicked, the test says so.
- What takes time after a click (an animation, a file, the network) is waited for with `t.until`, not with a guessed number of frames.
- A test is stopped after 180 s of real time. A crash is reported with its exit code, the stack is in `fan_log.txt` if the crash handler is on.
- Steps of `--play`, with `;` between them: `wait 60`, `press e`, `hold d 60`, `down e`, `up e`, `text hello`, `move 0.5 0.5`, `click 0.5 0.5`, `click Purchase`, `scroll -1`, `shot name`.
- Run: `game.exe --test [part of a name]`, `--test-list`, `--show` to watch at normal speed, `--play "hold d 60; press e; click Purchase; shot fuel"` to try something without rebuilding. Exit code 0 = all passed.
- Every test runs in its own process with a hidden, silent window, so each starts fresh and a crash fails only that test.
- Build: xmake `--FAN_TEST=y`, `./compile_main.sh --test`. Visual Studio: put `<Import Project="C:\libs\fan\fan\test\fan_test.props" Condition="'$(FanTest)'=='true'" />` right before the import of `Microsoft.Cpp.targets`, then build with the environment variable `FanTest=true`. It goes to `x64\<Configuration>Test`, the normal build is untouched.
- During a test `fan::time::now()`, `co_sleep`, delta time and gui time step 1/60 s a frame, and `fan::random` has a fixed seed. Not controlled: `std::chrono`, raw libuv timers, threads, async loading (use `t.until`). A loop that waits for `fan::time::now()` within one frame never ends.
- `fan_settings.json` and `imgui.ini` are neither read nor written. The game's own save files are: run in a copy if that matters.
- The test's timers run on the drawing thread. A program that runs its event loop on another thread (ECPS: the network on the main thread) then has two threads in one libuv loop: a double free that only the test has. Such a program needs the real timers in its test.
- A test needs at least one `co_await`. Gamepad input can't be scripted yet.
- A key pack struct in `kps_t` (`shapes_types.ixx`) must list its keys in the order `shape_add` gets them, else setters write into the wrong key (this broke `set_image` on particles).

## Pages in the browser

- `web/build.py --engine` builds a desktop program as a page with the desktop's own engine (see `web/README.md`). Write no second version of anything for the browser.
- `web\run.bat program.cpp` builds a program as a page and opens it, also from Visual Studio (`web/README.md`, "Build and run in one step").
- A game in its own folder with its own shaders, one line at the top of its .cpp, then `web\run.bat` with that file:
  `// web: --folder=../.. --shaders=custom_shaders --data=maps@/data/maps --release --fast` (the first two are explained in `web/README.md`).
- There is no game sound (`fan.audio`, `FAN_AUDIO`) in a page yet, only `fan.audio.stream`. Put `#if defined(FAN_AUDIO)` around what uses it.
- No screen saver while something plays: `fan::window_t::keep_screen_on(true, "a video plays")`, then `false`. Windows, Linux with D-Bus (KDE, GNOME; not a bare window manager), browser.
- MIDI keyboards: `#include <fan/audio/midi_input.h>`, `midi_input_t`, everywhere. In a page the first `open` asks the user, `asks_first()` says so, listing never asks. On Linux the callback comes inside `midi_os::wait`.
- 2D physics: `--physics`, after `web/box2d.sh` has run once. It is `FAN_PHYSICS_2D` of the desktop.
- A Vulkan call fan did not use before has to be added to `fan/web/vulkan/vulkan_web.cpp`, else the page does not link.
- Tell Vulkan what was written to mapped memory (`vmaFlushAllocation`), or ask for coherent memory. The page sends exactly that.
- A shader may pick `textures[...]` only by a push constant or by `instance_texture_ids`, and may not use subgroups: a browser has neither.
- A browser's video encoder on the graphics card has a framerate limit (Chrome on Windows: 120 at 1080p, 30 above) and `no-preference` falls to the processor without a word. Tell it a lower `framerate`, scale `bitrate` with it, and give it all pictures (`fan_web_js_encode`).
- Touch screen or mouse: `window.is_touch_used()` is true once the page was touched, always false on the desktop.
- `web/run.sh` given another file than a .cpp takes the .cpp with a `// web:` line from the folders above, else the last one it ran.
- A new function in `fan/video/screen.ixx` or another file that has its own version in `fan/web/engine` must be added there too, else pages do not compile.
- `size_t` and `uintptr_t` have 32 bits there: pass a `std::size_t&` where one is wanted, not a `std::uint64_t&`.

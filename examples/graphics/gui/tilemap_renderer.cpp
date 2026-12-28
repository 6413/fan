// web: --data=examples/engine_demos/practice_range/map.json@/data/map.json,examples/engine_demos/practice_range/sample_texture_pack.ftp@/data/sample_texture_pack.ftp --args=map.json
// walks around in a map made with the tilemap editor (tilemap_editor.cpp)
import std;
import fan;

using namespace fan::graphics;

int main(int argc, char** argv) {
  if (argc != 2) {
    fan::print("usage: map.json");
    return 1;
  }
  engine_t engine;
  engine.update_physics(true);

  tilemap_renderer_t renderer;
  auto map = renderer.open_map(argv[1], {.size = fan::vec2i(64, 32)});
  std::vector<fan::physics::entity_t> walls;
  renderer.iterate_tiles(map, [&](const auto& tile) {
    walls.push_back(engine.get_physics_context().create_box(fan::vec2(tile.position), tile.size));
  });

  auto player = physics::character_circle(fan::vec3(fan::vec2(renderer.get_spawn(map)), 0xFAAA - 1), 24.f);
  player.enable_default_movement();

  engine.loop([&] {
    fan::vec2 position = player.get_position();
    engine.camera_follow(position);
    renderer.update(map, position);
    gui::text("A, D: walk, Space: jump", position);
  });
}

// web: --data=effects@/data/effects,images/waterdrop.webp@/data/images/waterdrop.webp --args=effects/rain_front.json
// shows what the model maker (model_maker.cpp) saved, it follows the mouse
import std;
import fan;

using namespace fan::graphics;

int main(int argc, char** argv) {
  if (argc != 2) {
    fan::print("usage: model.json");
    return 1;
  }
  engine_t engine;
  std::vector<shape_t> shapes = shapes_from_json(argv[1]);
  std::vector<fan::vec3> places;
  for (auto& s : shapes) { places.push_back(s.get_position()); }

  engine.loop([&] {
    fan::vec2 mouse = engine.get_mouse_position(engine.orthographic_render_view);
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      shapes[i].set_position(fan::vec3(fan::vec2(places[i] - places[0]) + mouse, places[i].z));
    }
  });
}

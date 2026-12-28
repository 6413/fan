// web: --data=examples/engine_demos/practice_range/sample_texture_pack.ftp@/data/pack.ftp --args=pack.ftp
// shows the pictures in a texture pack
import std;
import fan;

using namespace fan::graphics;

int main(int argc, char** argv) {
  if (argc != 2) {
    fan::print("usage: pack.ftp");
    return 1;
  }
  engine_t engine;
  texture_pack_t pack;
  pack.open_compiled(argv[1]);

  engine.loop([&] {
    if (auto w = gui::window("Texture pack")) {
      pack.iterate_loaded_images([&](const texture_pack_t::texture_minor_decoded_t& t) {
        auto image = pack.get_pixel_data(t.unique_id).image;
        fan::vec2 whole = image.get_size(), from = t.position, size = t.size;
        gui::image(image, size * (64.f / std::max(size.x, size.y)), from / whole, (from + size) / whole);
        gui::same_line();
        gui::text(t.name, size);
      });
    }
  });
}

// cuts a picture into equal tiles and packs them as tile0, tile1, ...
import std;
import fan;

using namespace fan::graphics;

int main(int argc, char** argv) {
  if (argc != 5) {
    fan::print("usage: columns rows picture pack.ftp, for example: 2 2 tiles.png tiles.ftp");
    return 1;
  }
  engine_t engine;
  image_t image = engine.image_load(argv[3]);
  fan::vec2i tiles(std::stoi(argv[1]), std::stoi(argv[2]));

  texture_pack::internal_t pack;
  pack.open({.preferred_pack_size = fan::vec2ui(image.get_size())});
  texture_pack::internal_t::texture_properties_t p;
  p.uv_size = fan::vec2(1) / fan::vec2(tiles);
  for (int i = 0; i < tiles.x * tiles.y; ++i) {
    p.image_name = "tile" + std::to_string(i);
    p.uv_pos = p.uv_size * fan::vec2(i % tiles.x, i / tiles.x);
    if (pack.push_texture(image, p)) { fan::print("left out, its size is odd:", p.image_name); }
  }
  pack.process();
  pack.save_compiled(argv[4]);
}

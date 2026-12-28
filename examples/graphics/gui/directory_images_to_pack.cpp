// a texture pack in a window: pick pictures to add to it
import std;
import fan;

using namespace fan::graphics;

void add_to_pack(const std::vector<std::string_view>& paths, const std::string& file) {
  texture_pack::internal_t pack;
  pack.open({.preferred_pack_size = 1024});
  pack.load_compiled(file.c_str());
  texture_pack::internal_t::texture_properties_t p;
  p.visual_output = image_sampler_address_mode_e::clamp_to_edge;
  p.min_filter = p.mag_filter = image_filter_e::nearest;
  for (auto path : paths) {
    p.image_name = std::filesystem::path(path).stem().string();
    pack.push_texture(std::string(path), p);
  }
  pack.process();
  pack.save_compiled(file);
}

int main(int argc, char** argv) {
  std::string file = std::filesystem::absolute(argc > 1 ? argv[1] : "pack.ftp").string();
  engine_t engine;
  texture_pack_t pack;
  if (std::filesystem::exists(file)) { pack.open_compiled(file); }

  engine.loop([&] {
    if (auto w = gui::window("Texture pack")) {
      if (gui::button("Add pictures")) {
        open_files("webp,png,jpg", [&](std::vector<std::string_view> paths) {
          add_to_pack(paths, file);
          pack.open_compiled(file);
        });
      }
      int i = 0;
      pack.iterate_loaded_images([&](const texture_pack_t::texture_minor_decoded_t& t) {
        auto image = pack.get_pixel_data(t.unique_id).image;
        fan::vec2 whole = image.get_size(), from = t.position, size = t.size;
        if (i++ % 6) { gui::same_line(); }
        gui::image(image, size * (128.f / std::max(size.x, size.y)), from / whole, (from + size) / whole);
      });
    }
  });
}

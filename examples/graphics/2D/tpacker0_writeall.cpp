// packs a folder's pictures into one texture pack, each by its file name without the ending
import std;
import fan;

using namespace fan::graphics;

int main(int argc, char** argv) {
  if (argc != 3) {
    fan::print("usage: folder pack.ftp");
    return 1;
  }
  texture_pack::internal_t pack;
  pack.open({.preferred_pack_size = 1024});
  texture_pack::internal_t::texture_properties_t p;
  p.visual_output = image_sampler_address_mode_e::clamp_to_edge;
  p.min_filter = p.mag_filter = image_filter_e::nearest;
  fan::io::iterate_directory_files(argv[1], [&](const std::string& path) {
    p.image_name = std::filesystem::path(path).stem().string();
    if (pack.push_texture(path, p)) { fan::print("left out, not a picture or its size is odd:", path); }
  });
  pack.process();
  pack.save_compiled(argv[2]);
  fan::print("packs in the file:", pack.size());
}

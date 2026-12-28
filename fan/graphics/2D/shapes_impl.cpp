module;

#if defined (FAN_WINDOW)

#include <fan/utils/utility.h>

#include <fan/graphics/shape_macros.h>

#endif

module fan.graphics.shapes;

#if defined (FAN_WINDOW)

import fan.utility;
import fan.print;
#if defined(FAN_GUI)
import fan.graphics.gui.base;
#endif
import fan.graphics.image_load;
import fan.graphics.culling;
import fan.random;
import fan.io.file;
import fan.io.directory;
import fan.math.intersection;

#if defined(FAN_GUI)
  import fan.graphics.gui.text_logger;
#endif


#if defined(FAN_2D)

#define shaper_get_key_safe(return_type, kps_type, variable) \
  [key_pack] ()-> auto& { \
    auto o = fan::graphics::g_shapes->shaper.GetKeyOffset( \
      offsetof(fan::graphics::kps_t::CONCAT(_, kps_type), variable), \
      offsetof(fan::graphics::kps_t::kps_type, variable) \
    );\
    static_assert(std::is_same_v<decltype(fan::graphics::kps_t::kps_type::variable), fan::graphics::return_type>, "possibly unwanted behaviour"); \
    return *(fan::graphics::return_type*)&key_pack[o];\
  }()


#define shape_get_vi(shape) (*(fan::graphics::shapes::shape##_t::vi_t*)GetRenderData(fan::graphics::g_shapes->shaper))
#define shape_get_ri(shape) (*(fan::graphics::shapes::shape##_t::ri_t*)GetData(fan::graphics::g_shapes->shaper))
  #include "shapes.h"
  #include <fan/graphics/shape_functions.h>

template<typename T>
struct shape_pool_t {
  std::uint32_t alloc(const T& val) {
    if (!free_ids.empty()) {
      std::uint32_t id = free_ids.back();
      free_ids.pop_back();
      slots[id] = val;
      return id;
    }
    slots.push_back(val);
    return (std::uint32_t)slots.size() - 1;
  }
  void free(std::uint32_t id) {
    slots[id] = T{};
    free_ids.push_back(id);
  }
  T& get(std::uint32_t id) { return slots[id]; }
  std::vector<T> slots;
  std::vector<std::uint32_t> free_ids;
};


namespace {
  using shape_nr_t = decltype(fan::graphics::shapes::shape_t::NRI);

  struct child_node_t {
    shape_nr_t shape;
    fan::vec3 local_pos;
    fan::vec2 local_size;
    fan::vec3 local_angle;
  };

  static auto& get_shape_hierarchy() {
    static std::unordered_map<shape_nr_t, std::vector<child_node_t>> map;
    return map;
  }
  static auto& get_has_parent() {
    static std::unordered_map<shape_nr_t, shape_nr_t> map;
    return map;
  }

  void update_node_recursive(shape_nr_t p_nri, const fan::vec3& p_pos, const fan::vec2& p_size, const fan::vec3& p_angle) {
    auto it = get_shape_hierarchy().find(p_nri);
    if (it == get_shape_hierarchy().end()) return;

    f32_t c = std::cos(p_angle.z);
    f32_t s = std::sin(p_angle.z);

    auto& all_funcs = fan::graphics::shapes::get_shape_functions();

    for (auto& child : it->second) {
      fan::graphics::shaper_t::ShapeID_t c_id;
      c_id.NRI = child.shape;
      auto* c_handle = (fan::graphics::shapes::shape_t*)&c_id;

      fan::graphics::shapes::shape_ids_t::nr_t gid;
      gid.gint() = child.shape;
      auto& sd = fan::graphics::g_shapes->shape_ids[gid];
      auto& funcs = all_funcs[sd.shape_type];

      fan::vec3 scaled_local_pos = {
        child.local_pos.x * p_size.x,
        child.local_pos.y * p_size.y,
        child.local_pos.z
      };
      fan::vec3 offset{
        scaled_local_pos.x * c - scaled_local_pos.y * s,
        scaled_local_pos.x * s + scaled_local_pos.y * c,
        scaled_local_pos.z
      };

      c_handle->set_position(p_pos + offset);
      c_handle->set_size(p_size * child.local_size);
      c_handle->set_angle(p_angle + child.local_angle);
    }
  }

  void propagate_to_children(fan::graphics::shapes::shape_t* s) {
    auto* s_id = static_cast<fan::graphics::shaper_t::ShapeID_t*>(s);
    auto& all_funcs = fan::graphics::shapes::get_shape_functions();
    fan::graphics::shapes::shape_ids_t::nr_t gid;
    gid.gint() = s_id->NRI;
    auto& sd = fan::graphics::g_shapes->shape_ids[gid];
    auto& funcs = all_funcs[sd.shape_type];
    update_node_recursive(s_id->NRI, funcs.get_position(s), funcs.get_size(s), funcs.get_angle(s));
  }
}


namespace fan::graphics {

  template <typename props_t>
  static void init_shape_pool(shapes* s, std::uint8_t st) {
    auto* pool = new shape_pool_t<props_t>();
    s->shape_pool_storage[st] = pool;

    s->shape_props_getters[st] = [](void* p, std::uint32_t id) -> void* {
      return &static_cast<shape_pool_t<props_t>*>(p)->get(id);
    };
    s->shape_props_freers[st] = [](void* p, std::uint32_t id) {
      static_cast<shape_pool_t<props_t>*>(p)->free(id);
    };
    s->shape_props_copiers[st] = [](void* p, std::uint32_t src_id) -> std::uint32_t {
      return static_cast<shape_pool_t<props_t>*>(p)->alloc(
        static_cast<shape_pool_t<props_t>*>(p)->get(src_id)
      );
    };
    s->shape_props_allocers[st] = [](void* p, const void* src) -> std::uint32_t {
      return static_cast<shape_pool_t<props_t>*>(p)->alloc(*static_cast<const props_t*>(src));
    };
    s->shape_post_copy_fixups[st] = nullptr;
  }

  void shapes::shapes_init_pools(shapes* s) {
    #define INIT_POOL(name) init_shape_pool<fan::graphics::shapes::name##_t::properties_t>(s, fan::graphics::shape_type_t::name);
    #define GEN_SHAPES_EXPAND(name) INIT_POOL(name)
    #define SKIP(x)
    GEN_SHAPES(GEN_SHAPES_EXPAND, SKIP)

    // sprite and unlit_sprite need post-copy fixup for sprite_sheet_data.frame_update_nr
    s->shape_post_copy_fixups[shape_type_t::sprite] = [](void* p, std::uint32_t id) {
      auto& props = static_cast<shape_pool_t<shapes::sprite_t::properties_t>*>(p)->get(id);
      if constexpr (requires { props.sprite_sheet_data.frame_update_nr; }) {
        props.sprite_sheet_data.frame_update_nr.sic();
      }
    };
    s->shape_post_copy_fixups[shape_type_t::unlit_sprite] = [](void* p, std::uint32_t id) {
      auto& props = static_cast<shape_pool_t<shapes::unlit_sprite_t::properties_t>*>(p)->get(id);
      if constexpr (requires { props.sprite_sheet_data.frame_update_nr; }) {
        props.sprite_sheet_data.frame_update_nr.sic();
      }
    };
  }

  template <typename props_t>
  static void destroy_shape_pool(shapes* s, std::uint8_t st) {
    auto* pool = static_cast<shape_pool_t<props_t>*>(s->shape_pool_storage[st]);
    if (!pool) return;

    delete pool;
    s->shape_pool_storage[st] = nullptr;

    s->shape_props_getters[st] = nullptr;
    s->shape_props_freers[st] = nullptr;
    s->shape_props_copiers[st] = nullptr;
    s->shape_props_allocers[st] = nullptr;
    s->shape_post_copy_fixups[st] = nullptr;
  }

  void shapes::shapes_destroy_pools(shapes* s) {
    #define DESTROY_POOL(name) \
      destroy_shape_pool<fan::graphics::shapes::name##_t::properties_t>( \
        s, fan::graphics::shape_type_t::name);

    #undef  GEN_SHAPES_EXPAND
    #define GEN_SHAPES_EXPAND(name) DESTROY_POOL(name)
    #define SKIP(x)

    GEN_SHAPES(GEN_SHAPES_EXPAND, SKIP)
  }

  shapes::shape_ids_t::nr_t shapes::add_shape_impl(std::uint8_t st, const void* props_ptr) {
    shape_list_data_t sd{
      .data_nr = shape_props_allocers[st](shape_pool_storage[st], props_ptr),
      .shape_type = st
    };
    auto gnr = shape_ids.NewNodeLast();
    fan::graphics::g_shapes->shape_ids[gnr] = std::move(sd);
    return gnr;
  }

  shapes::shape_ids_t::nr_t shapes::clone_shape(shape_nr_t src_id) {
    shapes::shape_ids_t::nr_t src_gid;
    src_gid.gint() = src_id;
    auto& src_sd = fan::graphics::g_shapes->shape_ids[src_gid];

    std::uint32_t new_data_nr = shape_props_copiers[src_sd.shape_type](
      shape_pool_storage[src_sd.shape_type], src_sd.data_nr
    );

    if (shape_post_copy_fixups[src_sd.shape_type]) {
      shape_post_copy_fixups[src_sd.shape_type](
        shape_pool_storage[src_sd.shape_type], new_data_nr
      );
    }
    auto& sids = fan::graphics::g_shapes->shape_ids;
    // read from src_sd before newnodelast to not corrupt src_sd memory
    shape_list_data_t sd{
      .data_nr = new_data_nr,
      .shape_type = src_sd.shape_type
    };
    auto gnr = sids.NewNodeLast();
    sids.SetNodeData(gnr, std::move(sd));
    //sids[gnr] = std::move(sd);
    return gnr;
  }


  // warning does deep copy, addresses can die
  fan::graphics::context_shader_t shader_get(fan::graphics::shader_nr_t nr) {
    fan::graphics::context_shader_t context_shader;
    context_shader.vk = *(fan::vulkan::shader_t*)fan::graphics::ctx()->shader_get(fan::graphics::ctx(), nr);
    return context_shader;
  }


  #if defined(FAN_JSON)
  fan::json image_to_json(const fan::graphics::image_t& image) {
    fan::json image_json;
    if (image.iic()) {
      return image_json;
    }

    auto shape_data = (*fan::graphics::ctx().image_list)[image];
    if (shape_data.image_path.size()) {
      image_json["image_path"] = shape_data.image_path;
    }
    else {
      return image_json;
    }

    auto lp = fan::graphics::ctx()->image_get_settings(fan::graphics::ctx(), image);
    fan::graphics::image_load_properties_t defaults;
    if (lp.visual_output != defaults.visual_output) {
      image_json["image_visual_output"] = lp.visual_output;
    }
    if (lp.format != defaults.format) {
      image_json["image_format"] = lp.format;
    }
    if (lp.type != defaults.type) {
      image_json["image_type"] = lp.type;
    }
    if (lp.min_filter != defaults.min_filter) {
      image_json["image_min_filter"] = lp.min_filter;
    }
    if (lp.mag_filter != defaults.mag_filter) {
      image_json["image_mag_filter"] = lp.mag_filter;
    }

    return image_json;
  }

  fan::graphics::image_t json_to_image(const fan::json& image_json, const std::source_location& callers_path) {
    if (!image_json.contains("image_path")) {
      if (image_json.contains("image_color")) {
        return fan::graphics::image_t(image_json["image_color"].get<fan::color>());
      }
      return fan::graphics::ctx().default_texture;
    }

    std::string path = image_json["image_path"];
    std::string relative_path = fan::io::file::find_relative_path(
      path, 
      callers_path
    ).generic_string();
    if (!fan::io::file::exists(relative_path))
    {
      return fan::graphics::ctx().default_texture;
    }
    path = std::filesystem::absolute(relative_path).generic_string();

    fan::graphics::image_load_properties_t lp;

    if (image_json.contains("image_visual_output")) {
      lp.visual_output = image_json["image_visual_output"];
    }
    if (image_json.contains("image_format")) {
      lp.format = image_json["image_format"];
    }
    if (image_json.contains("image_type")) {
      lp.type = image_json["image_type"];
    }
    if (image_json.contains("image_min_filter")) {
      lp.min_filter = image_json["image_min_filter"];
    }
    if (image_json.contains("image_mag_filter")) {
      lp.mag_filter = image_json["image_mag_filter"];
    }
    fan::graphics::image_nr_t image = fan::graphics::ctx()->image_load_path_props(
      fan::graphics::ctx(),
      path,
      lp,
      callers_path
    );
    (*fan::graphics::ctx().image_list)[image].image_path = path;
    return image;
  }
#endif

#if defined(FAN_2D)

  std::size_t sprite_sheet_id_hash_t::operator()(const sprite_sheet_id_t& sheet_id) const noexcept {
    return std::hash<std::uint32_t>()(sheet_id.id);
  }

  std::size_t sprite_sheet_pair_hash_t::operator()(const std::pair<sprite_sheet_id_t, std::string>& p) const noexcept {
    std::size_t h1 = sprite_sheet_id_hash_t{}(p.first);
    std::size_t h2 = std::hash<std::string>{}(p.second);
    return h1 ^ (h2 << 1);
  }

  // cache path + file unique sprite_sheet id
  ss_cache_t& ss_cache() {
    static ss_cache_t cache;
    return cache;
  }

  ss_map_t& all_sprite_sheets() {
    static ss_map_t sheets;
    return sheets;
  }

  sprite_sheet_id_t& ss_counter() {
    static sprite_sheet_id_t counter = 0;
    return counter;
  }

  ss_lookup_t& ss_lookup() {
    static ss_lookup_t table;
    return table;
  }

  ss_shapes_t& shape_sprite_sheets() {
    static ss_shapes_t sheets;
    return sheets;
  }

  sprite_sheet_id_t& shape_ss_counter() {
    static sprite_sheet_id_t counter = 0;
    return counter;
  }

  sprite_sheet_t& get_sprite_sheet(sprite_sheet_id_t nr) {
    auto found_sheet = fan::graphics::all_sprite_sheets().find(nr);
    if (found_sheet == fan::graphics::all_sprite_sheets().end()) {
      fan::throw_error("Sprite sheet not found");
    }
    return found_sheet->second;
  }

  sprite_sheet_t& get_sprite_sheet(sprite_sheet_id_t shape_sprite_sheet_id, const std::string& sprite_sheet_name) {
    auto found = ss_lookup().find(std::make_pair(shape_sprite_sheet_id, sprite_sheet_name));
    if (found == ss_lookup().end()) {
      fan::throw_error("Failed to find sprite sheet:" + sprite_sheet_name);
    }
    return get_sprite_sheet(found->second);
  }

  std::vector<fan::graphics::sprite_sheet_id_t>& get_shape_sprite_sheets(sprite_sheet_id_t shape_sprite_sheet_id) {
    auto found = shape_sprite_sheets().find(shape_sprite_sheet_id);
    if (found == shape_sprite_sheets().end()) {
      fan::throw_error("Failed to find sprite sheet:" + std::to_string((std::uint32_t)shape_sprite_sheet_id));
    }
    return found->second;
  }

  void rename_shape_sprite_sheet(sprite_sheet_id_t shape_sprite_sheet_id, const std::string& old_name, const std::string& new_name) {
    auto& previous_sheets = shape_sprite_sheets()[shape_sprite_sheet_id];
    auto found = std::find_if(previous_sheets.begin(), previous_sheets.end(), [old_name](const sprite_sheet_id_t nr) {
      auto found = fan::graphics::all_sprite_sheets().find(nr);
      if (found == fan::graphics::all_sprite_sheets().end()) {
        fan::throw_error("Sprite sheet nr expired (bug)");
      }
      return found->second.name == old_name;
    });
    if (found == previous_sheets.end()) {
      fan::throw_error("Sprite sheet:" + old_name, ", not found");
    }
    sprite_sheet_id_t previous_sheet_id = *found;
    auto prev_found = fan::graphics::all_sprite_sheets().find(previous_sheet_id);
    if (prev_found == fan::graphics::all_sprite_sheets().end()) {
      fan::throw_error("Sprite sheet nr expired (bug)");
    }
    auto& previous_sheet = prev_found->second;
    {
      auto found = fan::graphics::ss_lookup().find(std::make_pair(shape_sprite_sheet_id, previous_sheet.name));
      if (found != fan::graphics::ss_lookup().end()) {
        fan::graphics::ss_lookup().erase(found);
      }
    }
    previous_sheet.name = new_name;
    fan::graphics::ss_lookup()[std::make_pair(shape_sprite_sheet_id, new_name)] = previous_sheet_id;
  }

  sprite_sheet_id_t add_shape_sprite_sheet(sprite_sheet_id_t new_sprite_sheet) {
    shape_sprite_sheets()[shape_ss_counter()].emplace_back(new_sprite_sheet);
    return shape_ss_counter()++;
  }

  sprite_sheet_id_t add_existing_sprite_sheet_shape(sprite_sheet_id_t existing_sprite_sheet, sprite_sheet_id_t shape_sprite_sheet_id, const sprite_sheet_t& new_sprite_sheet) {
    sprite_sheet_id_t new_sheet_id = existing_sprite_sheet;
    all_sprite_sheets()[existing_sprite_sheet] = new_sprite_sheet;
    if (!shape_sprite_sheet_id) {
      shape_sprite_sheet_id = add_shape_sprite_sheet(new_sheet_id);
      ss_lookup()[std::make_pair(shape_sprite_sheet_id, new_sprite_sheet.name)] = new_sheet_id;
      return shape_sprite_sheet_id;
    }
    ss_lookup()[std::make_pair(shape_sprite_sheet_id, new_sprite_sheet.name)] = new_sheet_id;
    auto found = shape_sprite_sheets().find(shape_sprite_sheet_id);
    if (found == shape_sprite_sheets().end()) {
      fan::throw_error("add_shape_sprite_sheet:given shape sprite_sheet id not found");
    }
    found->second.emplace_back(new_sheet_id);
    return shape_sprite_sheet_id;
  }

  sprite_sheet_id_t add_shape_sprite_sheet(sprite_sheet_id_t shape_sprite_sheet_id, const sprite_sheet_t& new_sprite_sheet) {
    sprite_sheet_id_t new_sheet_id = ss_counter()++;
    return add_existing_sprite_sheet_shape(new_sheet_id, shape_sprite_sheet_id, new_sprite_sheet);
  }

  bool is_sprite_sheet_finished(sprite_sheet_id_t nr, const fan::graphics::sprite_sheet_data_t& sd) {
    auto& sprite_sheet = fan::graphics::get_sprite_sheet(nr);
    return sd.current_frame == (int)sprite_sheet.selected_frames.size() - 1;
  }

  fan::graphics::sprite_sheet_t create_sprite_sheet(
    const std::string& name,
    const std::string& image_path,
    int hframes,
    int vframes,
    int fps,
    bool loop,
    std::uint32_t filter,
    const std::vector<int>& frames,
    const std::source_location& callers_path
  ) {
    fan::graphics::sprite_sheet_t sheet;
    sheet.name = name;
    sheet.fps = fps;
    sheet.loop = loop;

    fan::graphics::sprite_sheet_t::image_t img;
    fan::graphics::image_load_properties_t props;
    props.min_filter = filter;
    props.mag_filter = filter;
    img.image = fan::graphics::ctx()->image_load_path_props(fan::graphics::ctx(), image_path, props, callers_path);
    img.hframes = hframes;
    img.vframes = vframes;
    sheet.images.push_back(img);

    if (frames.empty()) {
      int total_frames = hframes * vframes;
      for (int i = 0; i < total_frames; ++i) {
        sheet.selected_frames.push_back(i);
      }
    }
    else {
      sheet.selected_frames = frames;
    }

    return sheet;
  }

  fan::graphics::sprite_sheet_t create_sprite_sheet(
    const std::string& name,
    fan::graphics::image_t image,
    int hframes,
    int vframes,
    int fps,
    bool loop,
    const std::vector<int>& frames
  ) {
    fan::graphics::sprite_sheet_t sheet;
    sheet.name = name;
    sheet.fps = fps;
    sheet.loop = loop;

    fan::graphics::sprite_sheet_t::image_t img;
    img.image = image;
    img.hframes = hframes;
    img.vframes = vframes;
    sheet.images.push_back(img);

    if (frames.empty()) {
      int total_frames = hframes * vframes;
      for (int i = 0; i < total_frames; ++i) {
        sheet.selected_frames.push_back(i);
      }
    }
    else {
      sheet.selected_frames = frames;
    }

    return sheet;
  }

  fan::graphics::sprite_sheet_t create_sprite_sheet_frames(
    const std::string& name,
    const std::string& directory,
    int fps,
    bool loop,
    const std::string& extension
  ) {
    std::vector<std::string> paths;
    fan::io::iterate_directory_sorted_by_name(
      fan::io::file::find_relative_path(directory),
      [&](const std::filesystem::directory_entry& entry) {
        if (entry.is_regular_file()
          && (extension.empty() || entry.path().extension() == extension)) {
          paths.push_back(entry.path().string());
        }
      }
    );

    std::vector<fan::graphics::image_t> frames(paths.begin(), paths.end());
    auto sheet = fan::graphics::sprite_sheet_t(name, fps, frames);
    sheet.loop = loop;
    return sheet;
  }

#if defined(FAN_JSON)
  fan::json sprite_sheet_serialize() {
    fan::json result = fan::json::object();
    fan::json animations_arr = fan::json::array();

    for (auto& sheet : all_sprite_sheets()) {
      fan::json ss;
      ss["name"] = sheet.second.name;
      ss["selected_frames"] = sheet.second.selected_frames;
      ss["fps"] = sheet.second.fps;
      ss["id"] = sheet.first.id;

      if (!sheet.second.images.empty()) {
        fan::json images_arr = fan::json::array();
        for (const auto& img : sheet.second.images) {
          images_arr.push_back(img);
        }
        ss["images"] = images_arr;
      }

      animations_arr.push_back(ss);
    }
    if (!animations_arr.empty()) {
      result["animations"] = animations_arr;
    }

    return result;
  }

  bool sprite_sheets_parse(std::string_view json_path, fan::json& json, const std::source_location& callers_path) {
    bool parsed = false;
    auto current_global_id = ss_counter().id;
    if (json.contains("animations")) {
      parsed = !json["animations"].empty();
      for (const auto& item : json["animations"]) {
        sprite_sheet_t sheet;
        sheet.name = item.value("name", std::string{});
        if (item.contains("selected_frames") && item["selected_frames"].is_array()) {
          sheet.selected_frames.clear();
          for (const auto& frame_json : item["selected_frames"]) {
            sheet.selected_frames.push_back(frame_json.get<int>());
          }
          if (item.contains("images")) {
            for (const auto& frame_json : item["images"]) {
              sprite_sheet_t::image_t img;
              img.assign(frame_json, callers_path);
              sheet.images.push_back(img);
            }
          }
        }
        else {
          sheet.selected_frames.clear();
        }
        sheet.fps = item.value("fps", 0.0f);
        sheet.loop = item.value("loop", true);

        sprite_sheet_id_t original_id = item.value("id", std::uint32_t());
        sprite_sheet_id_t new_id = original_id.id + current_global_id;
        auto found = ss_cache().find({original_id, std::filesystem::absolute(json_path).generic_string()});
        if (found == ss_cache().end()) {
          ss_cache()[{original_id, std::filesystem::absolute(json_path).generic_string()}] = new_id;
          ss_counter() = std::max(ss_counter().id, static_cast<std::uint32_t>(new_id.id + 1));
        }
        else {
          new_id = found->second;
        }
        all_sprite_sheets()[new_id] = sheet;
      }
    }

    // update sprite_sheet id table
    if (json.contains("shapes")) {
      for (auto& shape : json["shapes"]) {
        if (shape.contains("animations")) {
          for (auto& anim_id : shape["animations"]) {
            sprite_sheet_id_t original_id = anim_id.get<std::uint32_t>();
            sprite_sheet_id_t new_id = original_id.id + current_global_id;

            auto found = ss_cache().find({original_id, std::filesystem::absolute(json_path).generic_string()});
            if (found == ss_cache().end()) {
              ss_cache()[{original_id, std::filesystem::absolute(json_path).generic_string()}] = new_id;
              ss_counter() = std::max(ss_counter().id, static_cast<std::uint32_t>(new_id.id + 1));
            } else {
              new_id = found->second;
            }
            anim_id = new_id.id;
          }
        }
      }
    }
    return parsed;
  }
  #endif // FAN_JSON
#endif
}

namespace fan::graphics{
#if defined(FAN_2D)
  void shapes::shaper_deep_copy(shape_t* dst, const shape_t* const src, shaper_t::ShapeTypeIndex_t sti) {
    // alloc can be avoided inside switch
    std::uint8_t* KeyPack = new std::uint8_t[shaper.GetKeysSize(*static_cast<const shaper_t::ShapeID_t*>(src))];
    shaper.WriteKeys(*static_cast<const shaper_t::ShapeID_t*>(src), KeyPack);

    auto _vi = src->GetRenderData(shaper);
    auto vlen = shaper.GetRenderDataSize(sti);
    std::uint8_t* vi = new std::uint8_t[vlen];
    std::memcpy(vi, _vi, vlen);

    auto _ri = src->GetData(shaper);
    auto rlen = shaper.GetDataSize(sti);

    std::uint8_t* ri = new std::uint8_t[rlen];
    std::memcpy(ri, _ri, rlen);

    *dst = fan::graphics::g_shapes->shaper.add(
      sti,
      KeyPack,
      fan::graphics::g_shapes->shaper.GetKeysSize(*static_cast<const shaper_t::ShapeID_t*>(src)),
      vi,
      ri
    );

  #if defined(debug_shape_t)
    fan::print_impl("+", dst->NRI);
  #endif

    delete[] KeyPack;
    delete[] vi;
    delete[] ri;
  }

  shape_functions_t& shapes::get_shape_functions() {
    static shape_functions_t shape_functions_owner;

    // TODO remove init
    static bool init = true;
    if (init) {
      {
        auto& vf = shape_functions_owner[fan::graphics::shapes::shape_type_t::vfi];
        vf.get_position  = +[](const fan::graphics::shapes::shape_t* s) -> fan::vec3 { return fan::graphics::g_shapes->vfi.get_position(*s); };
        vf.set_position2 = +[](fan::graphics::shapes::shape_t* s, const fan::vec2& p) { fan::graphics::g_shapes->vfi.set_position(*s, fan::vec3(p, fan::graphics::g_shapes->vfi.get_position(*s).z)); };
        vf.set_position3 = +[](fan::graphics::shapes::shape_t* s, const fan::vec3& p) { fan::graphics::g_shapes->vfi.set_position(*s, p); };
        vf.get_size      = +[](const fan::graphics::shapes::shape_t* s) -> fan::vec2 { return fan::graphics::g_shapes->vfi.get_size(*s); };
        vf.set_size      = +[](fan::graphics::shapes::shape_t* s, const fan::vec2& sz) { fan::graphics::g_shapes->vfi.set_size(*s, sz); };
      }
      init = false;
    }
    return shape_functions_owner;
  }

  shapes::shape_t shapes::shape_functions_push_back(std::uint16_t shape_type, void* properties) {
    return get_shape_functions()[shape_type].push_back(properties);
  }


  shapes::shape_t::shape_t() {
    sic();
  }

  shapes::shape_t::shape_t(shape_t&& s) noexcept : shaper_t::ShapeID_t() {
    NRI = s.NRI;
    s.sic();
  }
  shapes::shape_t::shape_t(const shaper_t::ShapeID_t& s) : shape_t() {
    if (s.iic()) { return; }

    auto src_move = fan::graphics::culling::get_movement(
      *((fan::graphics::culling::culling_t*)g_shapes->visibility),
      *static_cast<const shaper_t::ShapeID_t*>(&s)
    );

    auto new_gid = g_shapes->clone_shape(s.NRI);
    this->gint() = new_gid.gint();

    if (!((fan::graphics::culling::culling_t*)g_shapes->visibility)->enabled) {
      push_shaper();
    }
    else {
      shaper_t::ShapeID_t new_sid;
      new_sid.NRI = new_gid.gint();
      fan::graphics::culling::add_shape(
        *((fan::graphics::culling::culling_t*)g_shapes->visibility), new_sid, src_move
      );
    }
  }
  shapes::shape_t::shape_t(const shape_t& s) 
    : shape_t(static_cast<const shaper_t::ShapeID_t&>(s)) {
    for (auto* child : s.get_children()) {
      auto child_nri = g_shapes->clone_shape(child->NRI);
      fan::vec3 local_pos = child->get_position() - get_position();
      f32_t c = std::cos(-get_angle().z);
      f32_t s = std::sin(-get_angle().z);
      fan::vec2 p_size = get_size();
      if (p_size.x == 0) p_size.x = 1;
      if (p_size.y == 0) p_size.y = 1;
      fan::vec3 neutral_pos{
        local_pos.x * c - local_pos.y * s,
        local_pos.x * s + local_pos.y * c,
        local_pos.z
      };
      neutral_pos.x /= p_size.x;
      neutral_pos.y /= p_size.y;
      get_shape_hierarchy()[NRI].push_back({child_nri.gint(), neutral_pos, child->get_size() / get_size(), child->get_angle() - get_angle()});
      get_has_parent()[child_nri.gint()] = NRI;
    }
  }
  shapes::shape_t& shapes::shape_t::operator=(shape_t&& s) noexcept {
    if (this == &s) return *this;

    if (!iic()) remove();

    NRI = s.NRI;
    s.sic();

    return *this;
  }
  shapes::shape_t& shapes::shape_t::operator=(const shape_t& s) {
    if (this == &s) { return *this; }
    if (!iic()) { remove(); }
    if (s.iic()) { return *this; }

    auto src_move = fan::graphics::culling::get_movement(
      *((fan::graphics::culling::culling_t*)g_shapes->visibility),
      *static_cast<const shaper_t::ShapeID_t*>(&s)
    );

    auto new_gid = g_shapes->clone_shape(s.NRI);
    this->gint() = new_gid.gint();

    if (!g_shapes->culling_enabled()) {
      push_shaper();
    }
    else {
      shaper_t::ShapeID_t new_sid;
      new_sid.NRI = new_gid.gint();
      fan::graphics::culling::add_shape(
        *((fan::graphics::culling::culling_t*)g_shapes->visibility), new_sid, src_move
      );
    }
    for (auto* child : s.get_children()) {
      auto child_nri = g_shapes->clone_shape(child->NRI);
      fan::vec3 local_pos = child->get_position() - get_position();
      f32_t c = std::cos(-get_angle().z);
      f32_t s = std::sin(-get_angle().z);
      fan::vec2 p_size = get_size();
      if (p_size.x == 0) p_size.x = 1;
      if (p_size.y == 0) p_size.y = 1;
      fan::vec3 neutral_pos{
        local_pos.x * c - local_pos.y * s,
        local_pos.x * s + local_pos.y * c,
        local_pos.z
      };
      neutral_pos.x /= p_size.x;
      neutral_pos.y /= p_size.y;
      get_shape_hierarchy()[NRI].push_back({child_nri.gint(), neutral_pos, child->get_size() / get_size(), child->get_angle() - get_angle()});
      get_has_parent()[child_nri.gint()] = NRI;
    }
    return *this;
  }
  shapes::shape_t::shape_t(shaper_t::ShapeID_t&& s) noexcept : shaper_t::ShapeID_t() {
    NRI = s.NRI;
    s.sic();
  }

  shapes::shape_t::~shape_t() {
    remove();
  }

  shapes::shape_t::operator bool() const {
    return !iic();
  }

  bool shapes::shape_t::operator==(const shape_t& shape) const {
    return NRI == shape.NRI;
  }

  void shapes::shape_t::remove() {
    if (iic()) {
      return;
    }

    remove_all_children();
    remove_from_parent();

    shapes::shape_ids_t::nr_t id;
    id.gint() = NRI;
    auto& sd = g_shapes->shape_ids[id];
    if(sd.shape_type == shape_type_t::vfi) {
      g_shapes->vfi.erase(get_visual_id());
      sic();
      return;
    }
    if (sd.shape_type == shape_type_t::sprite) {
      stop_sprite_sheet();
    }

    if (g_shapes->visibility) {
      fan::graphics::culling::remove_shape(*((fan::graphics::culling::culling_t*)g_shapes->visibility), get_id());
    }


    if (get_visual_id().iic() == false) {
      erase_shaper();
    }

    g_shapes->remove_shape(NRI);
    sic();
  }

  void shapes::shape_t::erase() {
    remove();
  }

  shaper_t::ShapeID_t shapes::shape_t::get_id() const {
    return static_cast<const shaper_t::ShapeID_t&>(*this);
  }

  bool shapes::shape_t::is_visible() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_visible(this);
  }

  void shapes::shape_t::set_visible(bool flag) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_visible(this, flag);
  }
  void shapes::shape_t::set_static(bool update) {
    auto& c = *((fan::graphics::culling::culling_t*)g_shapes->visibility);
    if (get_movement() == culling::movement_static && !update) return;
    culling::remove_shape(c, *this);
    culling::add_shape(c, *this, culling::movement_static);
  }
  void shapes::shape_t::set_dynamic() {
    auto& c = *((fan::graphics::culling::culling_t*)g_shapes->visibility);
    if (get_movement() == culling::movement_dynamic) return;
    culling::remove_shape(c, *this);
    culling::add_shape(c, *this, culling::movement_dynamic);
  }
  void shapes::shape_t::remove_culling() {
    auto& c = *((fan::graphics::culling::culling_t*)g_shapes->visibility);
    culling::remove_shape(c, *this);
  }
  std::uint8_t shapes::shape_t::get_movement() const {
    return fan::graphics::culling::get_movement(*((fan::graphics::culling::culling_t*)g_shapes->visibility), *static_cast<const shaper_t::ShapeID_t*>(this));
  }
  void shapes::shape_t::update_dynamic() {
    if (get_movement() == fan::graphics::culling::movement_dynamic) {
      culling::update_dynamic(*((fan::graphics::culling::culling_t*)g_shapes->visibility), *static_cast<const shaper_t::ShapeID_t*>(this));
    }
  }
  void shapes::shape_t::update_culling() {
    auto& c = *((fan::graphics::culling::culling_t*)g_shapes->visibility);
    if (c.registry.id_to_movement.find(*this) == c.registry.id_to_movement.end()) {
      return;
    }
    if (get_movement() == culling::movement_static) {
      set_static(true);
    }
    else {
      update_dynamic();
    }
  }

  void shapes::shape_t::push_shaper() {
    shapes::shape_ids_t::nr_t id;
    id.gint() = NRI;
    auto& sd = g_shapes->shape_ids[id];

    if (!sd.visual.iic()) {
      return;
    }

    switch (sd.shape_type) {
    case shape_type_t::rectangle: {
      auto& properties = get_properties<shapes::rectangle_t::properties_t>();

      shapes::rectangle_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.color = properties.color;
      vi.outline_color = properties.outline_color;
      vi.angle = properties.angle;
      vi.rotation_point = properties.rotation_point;

      shapes::rectangle_t::ri_t ri;
      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::rectangle, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::rectangle,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::sprite: {
      auto& properties = get_properties<shapes::sprite_t::properties_t>();

      shapes::sprite_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.angle = properties.angle;
      vi.flags = properties.flags;
      vi.tc_position = properties.tc_position;
      vi.tc_size = properties.tc_size;
      vi.parallax_factor = properties.parallax_factor;
      vi.seed = properties.seed;
      vi.texture_id = properties.image.valid() ? properties.image.NRI : fan::graphics::ctx().default_texture.NRI;
      vi.texture_id1 = properties.images[1].valid() ? properties.images[1].NRI : fan::graphics::ctx().default_texture.NRI;
      vi.texture_id2 = properties.images[2].valid() ? properties.images[2].NRI : fan::graphics::ctx().default_texture.NRI;
      vi.texture_id3 = properties.images[3].valid() ? properties.images[3].NRI : fan::graphics::ctx().default_texture.NRI;

      shapes::sprite_t::ri_t ri;
      ri.texture_pack_unique_id = properties.texture_pack_unique_id;
      ri.sprite_sheet_data = properties.sprite_sheet_data;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::sprite, vi, ri,
        Key_e::visible, (visible_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::shader, (fan::graphics::shader_raw_t)fan::graphics::g_shapes->shaper.GetShader(shape_type_t::sprite).gint(),
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::sprite,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );

      if (properties.sprite_sheet_data.start_sprite_sheet) {
        play_sprite_sheet();
      }
      break;
    }
    case shape_type_t::line: {
      auto& properties = get_properties<shapes::line_t::properties_t>();

      shapes::line_t::vi_t vi;
      vi.src = properties.src;
      vi.dst = properties.dst;
      vi.color = properties.color;
      vi.thickness = properties.thickness;

      shapes::line_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::line, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.src.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::line,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::circle: {
      auto& properties = get_properties<shapes::circle_t::properties_t>();

      shapes::circle_t::vi_t vi;
      vi.position = properties.position;
      vi.radius = properties.radius;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.outline_color = properties.outline_color;
      vi.outline_width = properties.outline_width;
      vi.angle = properties.angle;
      vi.flags = properties.flags;

      shapes::circle_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::circle, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::circle,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::light: {
      auto& properties = get_properties<shapes::light_t::properties_t>();

      shapes::light_t::vi_t vi;
      vi.position = properties.position;
      vi.parallax_factor = properties.parallax_factor;
      vi.size = properties.size;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.flags = properties.flags;
      vi.angle = properties.angle;
      vi.target_color = properties.target_color;
      vi.variance_speed = properties.variance_speed;
      vi.flicker_speed = properties.flicker_speed;
      vi.flicker_min = properties.flicker_min;
      vi.flicker_max = properties.flicker_max;
      vi.ease_types = properties.ease_types;
      vi.dynamic_flags = properties.dynamic_flags;
      vi.seed = properties.seed;
      shapes::light_t::ri_t ri;

      sd.visual = shape_add(sd.shape_type, vi, ri,
        Key_e::light, (std::uint8_t)0,
        Key_e::visible, (std::uint8_t)true,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)sd.shape_type,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::unlit_sprite: {
      auto& properties = get_properties<shapes::unlit_sprite_t::properties_t>();

      shapes::unlit_sprite_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.angle = properties.angle;
      vi.flags = properties.flags;
      vi.tc_position = properties.tc_position;
      vi.tc_size = properties.tc_size;
      vi.parallax_factor = properties.parallax_factor;
      vi.seed = properties.seed;
      vi.texture_id = properties.image.valid() ? properties.image.NRI : fan::graphics::ctx().default_texture.NRI;
      vi.texture_id1 = properties.images[1].valid() ? properties.images[1].NRI : fan::graphics::ctx().default_texture.NRI;
      vi.texture_id2 = properties.images[2].valid() ? properties.images[2].NRI : fan::graphics::ctx().default_texture.NRI;
      vi.texture_id3 = properties.images[3].valid() ? properties.images[3].NRI : fan::graphics::ctx().default_texture.NRI;

      shapes::unlit_sprite_t::ri_t ri;
      ri.texture_pack_unique_id = properties.texture_pack_unique_id;
      ri.sprite_sheet_data = properties.sprite_sheet_data;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::unlit_sprite, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::shader, (fan::graphics::shader_raw_t)fan::graphics::g_shapes->shaper.GetShader(shape_type_t::unlit_sprite).gint(),
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::unlit_sprite,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    // case shape_type_t::text: {
    //   auto& properties = get_properties<shapes::text_t::properties_t>(
    //     sd.shape_type,
    //     sd.data_nr
    //   );

    //   sd.visual = g_shapes->shaper.add(shape_type_t::text, nullptr, 0, nullptr, nullptr);
    //   break;
    // }
    case shape_type_t::capsule: {
      auto& properties = get_properties<shapes::capsule_t::properties_t>();

      shapes::capsule_t::vi_t vi;
      vi.position = properties.position;
      vi.center0 = properties.center0;
      vi.center1 = properties.center1;
      vi.radius = properties.radius;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.outline_color = properties.outline_color;
      vi.angle = properties.angle;
      vi.flags = properties.flags;

      shapes::capsule_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::capsule, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::capsule,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::polygon: {
      auto& properties = get_properties<shapes::polygon_t::properties_t>();

      if (properties.vertices.empty()) {
        fan::throw_error("Polygon vertices empty");
      }

      shapes::polygon_t::vi_t vi;
      shapes::polygon_t::ri_t ri;
      ri.shape_id = NRI;
      ri.vertex_count = (std::uint32_t)properties.vertices.size();
      ri.buffer_size = sizeof(fan::graphics::polygon_vertex_t) * ri.vertex_count;

      std::vector<fan::graphics::polygon_vertex_t> polygon_vertices(ri.vertex_count);
      for (std::uint32_t i = 0; i < ri.vertex_count; ++i) {
        polygon_vertices[i].position = properties.vertices[i].position;
        polygon_vertices[i].color = properties.vertices[i].color;
        polygon_vertices[i].offset = properties.position;
        polygon_vertices[i].angle = properties.angle;
        polygon_vertices[i].rotation_point = properties.rotation_point;
      }

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::polygon, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::polygon,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, (std::uint32_t)properties.vertices.size()
      );
      break;
    }
    case shape_type_t::grid: {
      auto& properties = get_properties<shapes::grid_t::properties_t>();

      shapes::grid_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.grid_size = properties.grid_size;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.angle = properties.angle;

      shapes::grid_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::grid, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::grid,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::particles: {
      auto& properties = get_properties<shapes::particles_t::properties_t>();

      shapes::particles_t::vi_t vi;
      shapes::particles_t::ri_t ri;
      ri.loop = properties.loop;
      ri.loop_enabled_time = properties.loop_enabled_time;
      ri.loop_disabled_time = properties.loop_disabled_time;
      ri.position = properties.position;

      ri.start_size = properties.start_size;
      ri.end_size = properties.end_size;

      ri.begin_color = properties.begin_color;
      ri.end_color = properties.end_color;

      ri.begin_time = properties.begin_time;
      ri.alive_time = properties.alive_time;
      ri.respawn_time = properties.respawn_time;
      ri.count = properties.count;

      ri.start_velocity = properties.start_velocity;
      ri.end_velocity = properties.end_velocity;
      ri.gravity = properties.gravity;
      ri.velocity_random = properties.velocity_random;
      ri.lifetime_random = properties.lifetime_random;
      ri.nested_trail = properties.nested_trail;

      ri.start_angle_velocity = properties.start_angle_velocity;
      ri.end_angle_velocity = properties.end_angle_velocity;

      ri.begin_angle = properties.begin_angle;
      ri.end_angle = properties.end_angle;
      ri.angle = properties.angle;

      ri.spawn_spacing = properties.spawn_spacing;
      ri.expansion_power = properties.expansion_power;

      ri.start_spread = properties.start_spread;
      ri.end_spread = properties.end_spread;

      ri.jitter_start = properties.jitter_start;
      ri.jitter_end = properties.jitter_end;
      ri.jitter_speed = properties.jitter_speed;

      ri.size_random_range = properties.size_random_range;
      ri.color_random_range = properties.color_random_range;
      ri.angle_random_range = properties.angle_random_range;

      ri.shape = properties.shape;
      ri.affected_by_lighting = properties.affected_by_lighting;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::particles, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::shader, (fan::graphics::shader_raw_t)fan::graphics::g_shapes->shaper.GetShader(shape_type_t::particles).gint(),
        Key_e::image, properties.image,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::particles,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::universal_image_renderer: {
      auto& properties = get_properties<shapes::universal_image_renderer_t::properties_t>();

      shapes::universal_image_renderer_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.tc_position = properties.tc_position;
      vi.tc_size = properties.tc_size;

      shapes::universal_image_renderer_t::ri_t ri;
      std::copy(&properties.images[1], &properties.images[0] + properties.images.size(), ri.images_rest.data());
      ri.format = properties.format;
      ri.image = properties.images[0];

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::universal_image_renderer, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::shader, (fan::graphics::shader_raw_t)fan::graphics::g_shapes->shaper.GetShader(shape_type_t::universal_image_renderer).gint(),
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::universal_image_renderer,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::gradient: {
      auto& properties = get_properties<shapes::gradient_t::properties_t>();

      shapes::gradient_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.color = properties.color;
      vi.angle = properties.angle;
      vi.rotation_point = properties.rotation_point;

      shapes::gradient_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::gradient, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::gradient,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::shadow: {
      auto& properties = get_properties<shapes::shadow_t::properties_t>();

      shapes::shadow_t::vi_t vi;
      vi.position = properties.position;
      vi.shape = properties.shape;
      vi.size = properties.size;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.flags = properties.flags;
      vi.angle = properties.angle;
      vi.light_position = properties.light_position;
      vi.light_radius = properties.light_radius;

      shapes::shadow_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::shadow, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::shadow,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::shader_shape: {
      auto& properties = get_properties<shapes::shader_shape_t::properties_t>();

      shapes::shader_shape_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.rotation_point = properties.rotation_point;
      vi.color = properties.color;
      vi.angle = properties.angle;
      vi.flags = properties.flags;
      vi.tc_position = properties.tc_position;
      vi.tc_size = properties.tc_size;
      vi.parallax_factor = properties.parallax_factor;
      vi.seed = properties.seed;

      shapes::shader_shape_t::ri_t ri;
      ri.images = properties.images;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::shader_shape, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::shader, (fan::graphics::shader_raw_t)properties.shader.gint(),
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::shader_shape,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      g_shapes->shaper.GetShader(shape_type_t::shader_shape) = properties.shader;
      break;
    }
    #if defined(FAN_3D)
    case shape_type_t::rectangle3d: {
      auto& properties = get_properties<shapes::rectangle3d_t::properties_t>();

      shapes::rectangle3d_t::vi_t vi;
      vi.position = properties.position;
      vi.size = properties.size;
      vi.color = properties.color;

      shapes::rectangle3d_t::ri_t ri;
      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::rectangle3d, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        //Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::rectangle3d,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    case shape_type_t::line3d: {
      auto& properties = get_properties<shapes::line3d_t::properties_t>();

      shapes::line3d_t::vi_t vi;
      vi.src = properties.src;
      vi.dst = properties.dst;
      vi.color = properties.color;

      shapes::line3d_t::ri_t ri;

      sd.visual = shape_add(
        (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::line3d, vi, ri,
        Key_e::visible, (std::uint8_t)true,
        //Key_e::depth, (std::uint16_t)properties.position.z,
        Key_e::blending, (std::uint8_t)properties.blending,
        Key_e::viewport, properties.viewport,
        Key_e::camera, properties.camera,
        Key_e::ShapeType, (fan::graphics::shaper_t::KeyTypeIndex_t)shape_type_t::line3d,
        Key_e::draw_mode, properties.draw_mode,
        Key_e::vertex_count, properties.vertex_count
      );
      break;
    }
    #endif
    default:
      fan::print_impl("unsupported shape type in push_shaper");
    }
  }

  void shapes::shape_t::erase_shaper() {
    if (get_shape_type() == shape_type_t::polygon) {
      auto& ri = get_shape_rdata<shapes::polygon_t>();
      ri.shape_id = 0;
      ri.vertex_count = 0;
      ri.buffer_size = 0;
    }
    shapes::shape_ids_t::nr_t id;
    id.gint() = NRI;

    auto& sd = g_shapes->shape_ids[id];
    if (sd.visual.iic()) {
      return;
    }

    g_shapes->shaper.remove(sd.visual);
    sd.visual.sic();
  }

  fan::graphics::shaper_t::ShapeID_t& shapes::shape_t::get_visual_id() const {
    shapes::shape_ids_t::nr_t id;
    id.gint() = NRI;

    auto& sd = g_shapes->shape_ids[id];
    return sd.visual;
  }

  shapes::shape_t* shapes::shape_t::get_visual_shape() const {
    return (fan::graphics::shapes::shape_t*)&get_visual_id();
  }

  // many things assume uint16_t so thats why not shaper_t::ShapeTypeIndex_t
  std::uint16_t shapes::shape_t::get_shape_type() const {
    auto& vs = get_visual_id();
    if (!vs.iic()) {
      return g_shapes->shaper.ShapeList[vs].sti;
    }
    shapes::shape_ids_t::nr_t id;
    id.gint() = NRI;

    auto& sd = g_shapes->shape_ids[id];
    return sd.shape_type;
  }

  SHAPE_PROP_SIMPLE(fan::color, color);
  SHAPE_PROP_SIMPLE(fan::vec3,  angle);
  void shapes::shape_t::set_angle(f32_t angle_z) {
    set_angle(fan::vec3(fan::vec2(get_angle().xy()), angle_z));
  }
  SHAPE_PROP_SIMPLE(fan::vec2,  rotation_point);
  SHAPE_PROP_SIMPLE(fan::vec2,  tc_position);
  SHAPE_PROP_SIMPLE(fan::vec2,  tc_size);
  SHAPE_PROP_SIMPLE(fan::vec2,  grid_size);
  SHAPE_PROP_SIMPLE(fan::color, outline_color);

  void set_particle_pos(shapes::shape_t* shape, fan::vec3 position) {
    if (shape->get_shape_type() == shape_type_t::particles) {
      g_shapes->visit_shape_draw_data(shape->NRI, [&](auto& props) {
        if constexpr (requires { props.position; }) {
          props.position = position;
        }
      });

      if (!shape->get_visual_id().iic()) {
        auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)
          shape->GetData(fan::graphics::g_shapes->shaper);
        ri.position = position;
      }
    }
  }

  void set_particle_pos(shapes::shape_t* shape, fan::vec2 position) {
    set_particle_pos(shape, fan::vec3(position, shape->get_position().z));
  }


  shape_t& shapes::shape_t::set_position(const fan::vec2& position) {
    if (fan::vec2(get_position()) == position) {
      return *this;
    }
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_position2(this, position);
    set_particle_pos(this, position);
    update_culling();
    propagate_to_children(this);
    return *this;
  }

  shape_t& shapes::shape_t::set_position(const fan::vec3& position) {
    if (get_position() == position) {
      return *this;
    }
    if (get_position().z == position.z) {
      set_position(fan::vec2(position)); // no need depth key update for nothing
      return *this;
    }
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_position3(this, position);
    set_particle_pos(this, position);
    update_culling();
    propagate_to_children(this);
    return *this;
  }

  void shapes::shape_t::set_local_position(const fan::vec3& local_pos) {
    auto parent_it = get_has_parent().find(NRI);
    if (parent_it == get_has_parent().end()) {
      set_position(local_pos);
      return;
    }

    auto p_nri = parent_it->second;
    
    for (auto& c : get_shape_hierarchy()[p_nri]) {
      if (c.shape == NRI) {
        fan::graphics::shaper_t::ShapeID_t p_id;
        p_id.NRI = p_nri;
        fan::graphics::shapes::shape_t* p_handle = (fan::graphics::shapes::shape_t*)&p_id;

        fan::vec2 p_size = p_handle->get_size();
        if (p_size.x == 0) p_size.x = 1;
        if (p_size.y == 0) p_size.y = 1;

        c.local_pos = {
          local_pos.x / p_size.x,
          local_pos.y / p_size.y,
          local_pos.z
        };

        fan::vec3 p_pos = p_handle->get_position();
        fan::vec3 p_angle = p_handle->get_angle();

        f32_t cos_a = std::cos(p_angle.z);
        f32_t sin_a = std::sin(p_angle.z);

        fan::vec3 offset{
          local_pos.x * cos_a - local_pos.y * sin_a,
          local_pos.x * sin_a + local_pos.y * cos_a,
          local_pos.z
        };

        set_position(p_pos + offset);
        return;
      }
    }
  }

  fan::vec3 shapes::shape_t::get_local_position() const {
    auto parent_it = get_has_parent().find(NRI);
    if (parent_it == get_has_parent().end()) {
      return get_position();
    }
    
    fan::graphics::shaper_t::ShapeID_t p_id;
    p_id.NRI = parent_it->second;
    fan::graphics::shapes::shape_t* p_handle = (fan::graphics::shapes::shape_t*)&p_id;
    fan::vec2 p_size = p_handle->get_size();

    for (const auto& c : get_shape_hierarchy()[parent_it->second]) {
      if (c.shape == NRI) return {c.local_pos.x * p_size.x, c.local_pos.y * p_size.y, c.local_pos.z};
    }
    
    return get_position();
  }  

  void shapes::shape_t::set_x(f32_t x) {
    set_position(fan::vec2(x, get_position().y));
    update_culling();
  }

  void shapes::shape_t::set_y(f32_t y) {
    set_position(fan::vec2(get_position().x, y));
    update_culling();
  }

  void shapes::shape_t::set_z(f32_t z) {
    set_position(fan::vec3(get_position().x, get_position().y, z));
  }

  void shapes::shape_t::set_depth(f32_t depth) {
    set_z(depth);
  }

  fan::vec3 shapes::shape_t::get_position() const {
    auto shape_type = get_shape_type();
    return fan::graphics::shapes::get_shape_functions()[shape_type].get_position(this);
  }

  f32_t shapes::shape_t::get_x() const {
    return get_position().x;
  }

  f32_t shapes::shape_t::get_y() const {
    return get_position().y;
  }

  f32_t shapes::shape_t::get_z() const {
    return get_position().z;
  }

  void shapes::shape_t::offset(fan::vec2 offset) {
    set_position(get_position() + offset);
  }

  shape_t& shapes::shape_t::set_size(const fan::vec2& size) {
    if (get_size() == size) {
      return *this;
    }
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_size(this, size);
    update_culling();
    propagate_to_children(this);
    return *this;
  }
  void shapes::shape_t::set_radius(f32_t radius) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_radius(this, radius);
    update_culling();
  }
  void shapes::shape_t::set_size3(const fan::vec3& size) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_size3(this, size);
    update_culling();
    propagate_to_children(this);
  }

  // returns half extents of draw
  fan::vec2 shapes::shape_t::get_size() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_size(this);
  }

  fan::vec3 shapes::shape_t::get_size3() {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_size3(this);
  }

  std::array<fan::color, 4> shapes::shape_t::get_colors() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_colors(this);
  }
  void shapes::shape_t::set_colors(const std::array<fan::color, 4>& colors) {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_colors(this, colors);
  }

  fan::basis shapes::shape_t::get_basis() const {
    auto zangle = get_angle().z;
    auto c = std::cos(zangle);
    auto s = std::sin(zangle);

    return fan::basis{
      .right = { c, s, 0 },
      .forward = { s, -c, 0 },
      .up = { 0, 0, 1 }
    };
  }

  fan::vec3 shapes::shape_t::get_forward() const {
    return get_basis().forward;
  }

  fan::vec3 shapes::shape_t::get_right() const {
    return get_basis().right;
  }

  fan::vec3 shapes::shape_t::get_up() const {
    return get_basis().up;
  }

  fan::mat3 shapes::shape_t::get_rotation_matrix() const {
    return get_basis();
  }

  fan::vec3 shapes::shape_t::transform(const fan::vec3& local) const {
    // sign conflict, when forward y is -1, then moving y by -1 would move it down when we want it up
    // so flip the y sign since coordinate system is +y down
    fan::vec3 flipped_y{ local.x, -local.y, local.z };
    return get_position() + get_basis() * flipped_y;
  }

  fan::mat4 shapes::shape_t::get_transform() const {
    fan::mat4 m = fan::mat4::identity();
    m = m.translate(get_position());
    m = m * get_rotation_matrix();
    m = m.scale(get_size());
    return m;
  }

  fan::physics::aabb_t shapes::shape_t::get_aabb() const {

    switch (get_shape_type()) {
    case shape_type_t::circle:
      return { get_position() - get_radius(), get_position() + get_radius()};
    case shape_type_t::capsule:
      return { get_position() - get_radius(), get_position() + get_radius() };
    }

    fan::vec2 pos = get_position();
    fan::vec2 he = get_size(); // half extents
    f32_t cs = std::cos(get_angle().z);
    f32_t sn = std::sin(get_angle().z);
    fan::vec2 pivot = get_rotation_point();
    static constexpr auto flt_max = std::numeric_limits<f32_t>::max();
    fan::vec2 minp(flt_max, flt_max), maxp(-flt_max, -flt_max);

    for (int i = -1; i <= 1; i += 2) {
      for (int j = -1; j <= 1; j += 2) {
        fan::vec2 r = { i * he.x - pivot.x, j * he.y - pivot.y };
        r = { r.x * cs - r.y * sn, r.x * sn + r.y * cs };
        r += pos + pivot;
        minp.x = std::min(minp.x, r.x);
        minp.y = std::min(minp.y, r.y);
        maxp.x = std::max(maxp.x, r.x);
        maxp.y = std::max(maxp.y, r.y);
      }
    }

    return { minp, maxp };
  }

  fan::vec2 shapes::shape_t::get_image_sign() const {
    return get_tc_size().sign();
  }
  void shapes::shape_t::set_image_sign(const fan::vec2& sign) {
    fan::vec2 desired_sign = {
      (f32_t)fan::math::sgn(sign.x),
      (f32_t)fan::math::sgn(sign.y)
    };

    fan::vec2 tc = get_tc_size();
    fan::vec2 current_sign = tc.sign();

    bool did_change = current_sign != desired_sign;

    set_tc_size({
      std::abs(tc.x) * desired_sign.x,
      std::abs(tc.y) * desired_sign.y
    });

    if (did_change) {
      g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
        if constexpr (requires { props.sprite_sheet_data; }) {
          props.sprite_sheet_data.previous_frame = props.sprite_sheet_data.current_frame;
          props.sprite_sheet_data.last_sign = {
            (std::int8_t)desired_sign.x,
            (std::int8_t)desired_sign.y
          };
          if (!get_visual_id().iic() && has_sprite_sheet()) {
            set_sprite_sheet_next_frame(props.sprite_sheet_data.current_frame);
          }
        }
      });
    }
  }

  bool shapes::shape_t::load_tp(fan::graphics::texture_pack::ti_t* ti) {
    auto st = get_shape_type();

    g_shapes->visit_shape_draw_data(NRI, [&](auto& properties) {
      if constexpr (requires { properties.texture_pack_unique_id; }) {
        properties.texture_pack_unique_id = ti->unique_id;
      }
    });

    if (get_visual_id().iic()) {
      return false;
    }

    if (st == fan::graphics::shapes::shape_type_t::sprite ||
      st == fan::graphics::shapes::shape_type_t::unlit_sprite) {
      auto image = ti->image;
      set_image(image);
      set_tc_position(ti->position / image.get_size());
      set_tc_size(ti->size / image.get_size());
      if (st == fan::graphics::shapes::shape_type_t::sprite) {
        sprite_t::ri_t* ram_data = (sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
        ram_data->texture_pack_unique_id = ti->unique_id;
      }
      else if (st == fan::graphics::shapes::shape_type_t::unlit_sprite) {
        unlit_sprite_t::ri_t* ram_data = (unlit_sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
        ram_data->texture_pack_unique_id = ti->unique_id;
      }
      return false;
    }
    fan::throw_error("invalid function call for current shape:"_str + std::string(shape_names[st]));
    return true;
  }

  fan::graphics::texture_pack::ti_t shapes::shape_t::get_tp() const {
    fan::graphics::texture_pack::ti_t ti;
    ti.unique_id = get_tp_unique();
    ti.image = get_image();
    ti.position = get_tc_position() * ti.image.get_size();
    ti.size = get_tc_size() * ti.image.get_size();
    return ti;
    //return fan::graphics::shapes::get_shape_functions()[g_shapes->shaper.GetSTI(*this)].get_tp(this);
  }

  bool shapes::shape_t::set_tp(fan::graphics::texture_pack::ti_t* ti) {
    return load_tp(ti);
  }

  fan::graphics::texture_pack::unique_t shapes::shape_t::get_tp_unique() const {
    fan::graphics::texture_pack::unique_t unique;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& properties) {
      if constexpr (requires { properties.texture_pack_unique_id; }) {
        unique = properties.texture_pack_unique_id;
      }
    });
    return unique;
  }

  fan::graphics::camera_t shapes::shape_t::get_camera() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_camera(this);
  }

  void shapes::shape_t::set_camera(fan::graphics::camera_t camera) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_camera(this, camera);
  }

  fan::graphics::viewport_t shapes::shape_t::get_viewport() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_viewport(this);
  }

  void shapes::shape_t::set_viewport(fan::graphics::viewport_t viewport) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_viewport(this, viewport);
  }

  render_view_t shapes::shape_t::get_render_view() const {
    render_view_t r;
    r.camera = get_camera();
    r.viewport = get_viewport();
    return r;
  }

  void shapes::shape_t::set_render_view(const fan::graphics::render_view_t& render_view) {
    set_camera(render_view.camera);
    set_viewport(render_view.viewport);
  }

  fan::graphics::image_t shapes::shape_t::get_image() const {
    auto st = get_shape_type();
    if (get_shape_type() == fan::graphics::shape_type_t::universal_image_renderer) {
      if (!get_visual_id().iic()) {
        return fan::graphics::shapes::get_shape_functions()[st].get_image(this);
      }
      return get_properties<shapes::universal_image_renderer_t::properties_t>().images[0];
    }
    if (fan::graphics::shapes::get_shape_functions()[st].get_image) {
      return fan::graphics::shapes::get_shape_functions()[st].get_image(this);
    }
    return fan::graphics::ctx().default_texture;
  }

  void shapes::shape_t::set_image(fan::graphics::image_t image) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_image(this, image);
  }

  fan::graphics::image_data_t& shapes::shape_t::get_image_data() {
    return (*fan::graphics::ctx().image_list)[get_image()];
  }

  std::array<fan::graphics::image_t, 30> shapes::shape_t::get_images() const {
    auto shape_type = get_shape_type();
    if (shape_type == shape_type_t::sprite) {
      if (auto* vi = (const sprite_t::vi_t*)GetRenderData(fan::graphics::g_shapes->shaper)) {
        std::array<fan::graphics::image_t, 30> ret;
        ret[0].gint() = vi->texture_id;
        ret[1].gint() = vi->texture_id1;
        ret[2].gint() = vi->texture_id2;
        ret[3].gint() = vi->texture_id3;
        return ret;
      }
      // culled (no visual) - fall back to draw data which is source of truth
      std::array<fan::graphics::image_t, 30> ret{};
      g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
        if constexpr (requires { props.image; props.images; }) {
          if constexpr (std::tuple_size_v<std::remove_cvref_t<decltype(props.images)>> == ret.size()) {
            ret = props.images;
          }
          else {
            for (std::size_t i = 1; i < ret.size() && i < props.images.size(); ++i) {
              ret[i] = props.images[i];
            }
          }
          ret[0] = props.image;
        }
        else if constexpr (requires { props.image; }) {
          ret[0] = props.image;
        }
        else if constexpr (requires { props.images; }) {
          for (std::size_t i = 0; i < ret.size() && i < props.images.size(); ++i) {
            ret[i] = props.images[i];
          }
        }
      });
      return ret;
    }
    else if (shape_type == shape_type_t::unlit_sprite) {
      if (auto* vi = (const unlit_sprite_t::vi_t*)GetRenderData(fan::graphics::g_shapes->shaper)) {
        std::array<fan::graphics::image_t, 30> ret;
        ret[0].gint() = vi->texture_id;
        ret[1].gint() = vi->texture_id1;
        ret[2].gint() = vi->texture_id2;
        ret[3].gint() = vi->texture_id3;
        return ret;
      }
      std::array<fan::graphics::image_t, 30> ret{};
      g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
        if constexpr (requires { props.image; props.images; }) {
          if constexpr (std::tuple_size_v<std::remove_cvref_t<decltype(props.images)>> == ret.size()) {
            ret = props.images;
          }
          else {
            for (std::size_t i = 1; i < ret.size() && i < props.images.size(); ++i) {
              ret[i] = props.images[i];
            }
          }
          ret[0] = props.image;
        }
        else if constexpr (requires { props.image; }) {
          ret[0] = props.image;
        }
        else if constexpr (requires { props.images; }) {
          for (std::size_t i = 0; i < ret.size() && i < props.images.size(); ++i) {
            ret[i] = props.images[i];
          }
        }
      });
      return ret;
    }
    else if (shape_type == shape_type_t::universal_image_renderer) {
      shapes::shape_ids_t::nr_t id;
      id.gint() = NRI;
      auto& imgs = get_properties<shapes::universal_image_renderer_t::properties_t>().images;

      std::array<fan::graphics::image_t, 30> ret;
      std::copy(imgs.begin(), imgs.end(), ret.data());
      return ret;
    }
  #if FAN_DEBUG >= fan_debug_medium
    fan::throw_error("only for sprite and unlit_sprite");
  #endif
    return {};
  }

  void shapes::shape_t::set_images(const std::array<fan::graphics::image_t, 30>& images) {
    auto shape_type = get_shape_type();
    g_shapes->visit_shape_draw_data(NRI, [&](auto& properties) {
      if constexpr (requires {
        properties.images;
        requires std::tuple_size_v<std::remove_reference_t<decltype(properties.images)>> == std::tuple_size_v<std::remove_cvref_t<decltype(images)>>;
      }) {
        properties.images = images;
      }
      if constexpr (requires { properties.image; }) {
        properties.image = images[0];
      }
    });
    auto default_nri = fan::graphics::ctx().default_texture.NRI;
    if (shape_type == shape_type_t::sprite) {
      if (auto* vi = (sprite_t::vi_t*)GetRenderData(fan::graphics::g_shapes->shaper)) {
        vi->texture_id = images[0].valid() ? images[0].NRI : default_nri;
        vi->texture_id1 = images[1].valid() ? images[1].NRI : default_nri;
        vi->texture_id2 = images[2].valid() ? images[2].NRI : default_nri;
        vi->texture_id3 = images[3].valid() ? images[3].NRI : default_nri;
      }
    }
    else if (shape_type == shape_type_t::unlit_sprite) {
      if (auto* vi = (unlit_sprite_t::vi_t*)GetRenderData(fan::graphics::g_shapes->shaper)) {
        vi->texture_id = images[0].valid() ? images[0].NRI : default_nri;
        vi->texture_id1 = images[1].valid() ? images[1].NRI : default_nri;
        vi->texture_id2 = images[2].valid() ? images[2].NRI : default_nri;
        vi->texture_id3 = images[3].valid() ? images[3].NRI : default_nri;
      }
    }
  #if FAN_DEBUG >= fan_debug_medium
    else {
      fan::throw_error("only for sprite and unlit_sprite");
    }
  #endif
  }

  fan::vec2 shapes::shape_t::get_parallax_factor() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_parallax_factor(this);
  }
  void shapes::shape_t::set_parallax_factor(fan::vec2 parallax_factor) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_parallax_factor(this, parallax_factor);
  }

  std::uint32_t shapes::shape_t::get_flags() const {
    auto f = fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_flags;
    if (f) {
      return f(this);
    }
    return 0;
  }

  void shapes::shape_t::set_flags(std::uint32_t flag) {
    auto st = get_shape_type();
    return fan::graphics::shapes::get_shape_functions()[st].set_flags(this, flag);
  }

  fan::color shapes::shape_t::get_target_color() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_target_color(this);
  }
  void shapes::shape_t::set_target_color(const fan::color& v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_target_color(this, v);
  }

  f32_t shapes::shape_t::get_variance_speed() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_variance_speed(this);
  }
  void shapes::shape_t::set_variance_speed(f32_t v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_variance_speed(this, v);
  }

  f32_t shapes::shape_t::get_flicker_speed() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_flicker_speed(this);
  }
  void shapes::shape_t::set_flicker_speed(f32_t v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_flicker_speed(this, v);
  }

  f32_t shapes::shape_t::get_flicker_min() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_flicker_min(this);
  }
  void shapes::shape_t::set_flicker_min(f32_t v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_flicker_min(this, v);
  }

  f32_t shapes::shape_t::get_flicker_max() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_flicker_max(this);
  }
  void shapes::shape_t::set_flicker_max(f32_t v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_flicker_max(this, v);
  }

  std::uint32_t shapes::shape_t::get_ease_types() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_ease_types(this);
  }
  void shapes::shape_t::set_ease_types(std::uint32_t v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_ease_types(this, v);
  }

  std::uint32_t shapes::shape_t::get_dynamic_flags() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_dynamic_flags(this);
  }
  void shapes::shape_t::set_dynamic_flags(std::uint32_t v) {
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_dynamic_flags(this, v);
  }

  f32_t shapes::shape_t::get_radius() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_radius(this);
  }

  fan::vec3 shapes::shape_t::get_src() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_src(this);
  }

  fan::vec2 shapes::shape_t::get_dst() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_dst(this);
  }

  f32_t shapes::shape_t::get_outline_size() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_outline_size(this);
  }

  static void set_pixel_format_shader(fan::graphics::shader_t shader, std::uint8_t format) {

    const char* vs_path = "shaders/vulkan/2D/objects/universal_image_renderer.vert";

    std::string_view fs_path;
    switch (format) {
      // the same shader: it samples each plane at the picture's own place, the planes' sizes don't matter to it
      case fan::graphics::image_format_e::yuv420p:
      case fan::graphics::image_format_e::yuv444p:
        fs_path = "shaders/vulkan/2D/objects/yuv420p.frag";
        break;
      case fan::graphics::image_format_e::nv12:
        fs_path = "shaders/vulkan/2D/objects/nv12.frag";
        break;
      default:
        fan::throw_error("unimplemented format");
    }

    fan::graphics::ctx()->shader_set_vertex(
      fan::graphics::ctx(),
      shader,
      vs_path,
      read_shader(vs_path)
    );

    auto fs = read_shader(fs_path);
    fan::graphics::ctx()->shader_set_fragment(fan::graphics::ctx(), shader, fs_path, fs);
    fan::graphics::ctx()->shader_compile(fan::graphics::ctx(), shader);
  }
  void shapes::shape_t::reload(std::uint8_t format, void** image_data, const fan::vec2& image_size) {
    reload_planes(format, image_size, [image_data](fan::graphics::image_t image, std::uint32_t plane, const fan::vec2ui& plane_size,
      const fan::graphics::image_load_properties_t& lp) {
      fan::image::info_t image_info;
      image_info.data = image_data[plane];
      image_info.size = plane_size;
      fan::graphics::ctx()->image_reload_image_info_props(fan::graphics::ctx(), image, image_info, lp);
    });
  }
  void shapes::shape_t::reload_planes(std::uint8_t format, const fan::vec2& image_size,
    const std::function<void(fan::graphics::image_t image, std::uint32_t plane, const fan::vec2ui& plane_size,
      const fan::graphics::image_load_properties_t& lp)>& load) {
    fan::graphics::image_t current_image = get_image();
    std::uint32_t filter = fan::graphics::image_filter_e::linear;
    if (!current_image.iic()) {
      auto& settings = fan::graphics::ctx()->image_get_settings(fan::graphics::ctx(), current_image);
      filter = settings.min_filter;
    }

    shapes::shape_ids_t::nr_t id;
    id.gint() = NRI;
    auto& props = get_properties<shapes::universal_image_renderer_t::properties_t>();

    std::uint8_t image_count_new = fan::graphics::get_channel_amount(format);
    std::uint8_t image_count_old = fan::graphics::get_channel_amount(props.format);

    if (format != props.format) {
      auto sti = get_shape_type();
      auto shader = g_shapes->shaper.GetShader(sti);
      set_pixel_format_shader(shader, format);

      if (image_count_new < image_count_old) {
        std::uint8_t textures_to_remove = image_count_old - image_count_new;
        if (current_image.iic() || current_image == fan::graphics::ctx().default_texture) {
          textures_to_remove = 0;
        }

        for (std::uint32_t i = 0; i < textures_to_remove; ++i) {
          std::uint32_t index = image_count_old - i - 1;
          if (index == 0) {
            fan::graphics::ctx()->image_erase(fan::graphics::ctx(), current_image);
            current_image = fan::graphics::ctx().default_texture;
            set_image(current_image);
            props.images[0] = current_image;
          }
          else {
            fan::graphics::ctx()->image_erase(fan::graphics::ctx(), props.images[index]);
            props.images[index] = fan::graphics::ctx().default_texture;
          }
        }
      }
      else if (image_count_new > image_count_old) {
        for (std::uint32_t i = image_count_old; i < image_count_new; ++i) {
          props.images[i] = fan::graphics::ctx()->image_create(fan::graphics::ctx());
        }
      }
    }

    current_image = get_image();

    for (std::uint32_t i = 0; i < image_count_new; ++i) {
      if (i == 0) {
        if (current_image.iic() || current_image == fan::graphics::ctx().default_texture) {
          current_image = fan::graphics::ctx()->image_create(fan::graphics::ctx());
        }
        props.images[0] = current_image;
        set_image(current_image);
      }
      else {
        if (props.images[i].iic() || props.images[i] == fan::graphics::ctx().default_texture) {
          props.images[i] = fan::graphics::ctx()->image_create(fan::graphics::ctx());
        }
      }
    }

    for (std::uint32_t i = image_count_new; i < props.images.size(); ++i) {
      props.images[i] = fan::graphics::ctx().default_texture;
    }

    for (std::uint32_t i = 0; i < image_count_new; ++i) {
      auto lp = fan::graphics::get_image_properties<image_load_properties_t>(format)[i];
      lp.min_filter = filter;
      if (filter == fan::graphics::image_filter_e::linear ||
        filter == fan::graphics::image_filter_e::nearest) {
        lp.mag_filter = filter;
      }
      else {
        lp.mag_filter = fan::graphics::image_filter_e::linear;
      }
      load(props.images[i], i, fan::vec2ui(fan::graphics::get_image_sizes(format, image_size)[i]), lp);
    }

    if (!get_visual_id().iic()) {
      set_image(props.images[0]);

      auto& ri = *(universal_image_renderer_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
      std::fill(ri.images_rest.begin(), ri.images_rest.end(), fan::graphics::ctx().default_texture);
      if (image_count_new > 1) {
        std::copy_n(props.images.begin() + 1, image_count_new - 1, ri.images_rest.begin());
      }
      ri.format = format;
      ri.image = props.images[0];
    }

    props.format = format;
  }

  void shapes::shape_t::reload(std::uint8_t format, const fan::vec2& image_size) {
    void* data[4]{};
    reload(format, data, image_size);
  }

  void shapes::shape_t::reload(std::uint8_t format, fan::graphics::image_t images[4]) {
    auto& props = get_properties<shapes::universal_image_renderer_t::properties_t>();
    auto image_count = fan::graphics::get_channel_amount(format);

    if (format != props.format) {
      auto sti = get_shape_type();
      auto shader = g_shapes->shaper.GetShader(sti);
      set_pixel_format_shader(shader, format);
    }

    std::fill(props.images.begin(), props.images.end(), fan::graphics::ctx().default_texture);
    for (std::uint32_t i = 0; i < image_count; ++i) {
      props.images[i] = images[i];
    }

    set_image(props.images[0]);

    if (!get_visual_id().iic()) {
      auto& ri = *(universal_image_renderer_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
      std::fill(ri.images_rest.begin(), ri.images_rest.end(), fan::graphics::ctx().default_texture);
      for (std::uint32_t i = 1; i < image_count; ++i) {
        ri.images_rest[i - 1] = images[i];
      }
      ri.format = format;
      ri.image = props.images[0];
    }

    props.format = format;
  }
  void shapes::shape_t::set_line(const fan::vec2& src, const fan::vec2& dst) {
    auto st = get_shape_type();
    if (st == fan::graphics::shapes::shape_type_t::line) {
      fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_line(this, src, dst);
    }
    update_culling();
  #if defined(FAN_3D)
    if (st == fan::graphics::shapes::shape_type_t::line3d) {
      auto data = reinterpret_cast<line3d_t::vi_t*>(GetRenderData(fan::graphics::g_shapes->shaper));
      data->src = fan::vec3(src.x, src.y, 0);
      data->dst = fan::vec3(dst.x, dst.y, 0);
    }
  #endif
  }

  bool shapes::shape_t::is_mouse_inside() {
    switch (get_shape_type()) {
    case shape_type_t::rectangle: {
      return fan::math::d2::aabb_point_inside(
        get_mouse_position(get_camera(), get_viewport()),
        get_position(),
        get_size()
      );
    }
    default: {
      break;
    }
    }
    return false;
  }

#if defined(FAN_PHYSICS_2D)
  bool shapes::shape_t::intersects(const fan::graphics::shapes::shape_t& shape) const {
    switch (get_shape_type()) {
    case shape_type_t::capsule: // inaccurate
    case shape_type_t::shader_shape:
    case shape_type_t::unlit_sprite:
    case shape_type_t::sprite:
    case shape_type_t::rectangle: {
      fan::physics::aabb_t aabb = get_aabb();
      fan::physics::aabb_t aabb2 = shape.get_aabb();
      return fan::math::d2::aabb_intersects_aabb(
        aabb.min + (aabb.max - aabb.min) / 2.f,
        (aabb.max - aabb.min) / 2.f,
        aabb2.min + (aabb2.max - aabb2.min) / 2.f,
        (aabb2.max - aabb2.min) / 2.f
      );
    }
    }
    return false;
  }

  bool shapes::shape_t::collides(const fan::graphics::shapes::shape_t& shape) const {
    return intersects(shape);
  }

  bool shapes::shape_t::point_inside(const fan::vec2& point) const {
    switch (get_shape_type()) {
    case shape_type_t::capsule: // inaccurate
    case shape_type_t::shader_shape:
    case shape_type_t::unlit_sprite:
    case shape_type_t::sprite:
    case shape_type_t::rectangle: {
      fan::physics::aabb_t aabb = get_aabb();
      fan::vec2 size = aabb.max - aabb.min;
      return fan::math::d2::rectangle_point_inside(
        aabb.min,
        fan::vec2(aabb.min.x + size.x, aabb.min.y),
        aabb.max,
        fan::vec2(aabb.min.x, aabb.min.y + size.y),
        point
      );
    }
    case shape_type_t::circle: {
      return fan::math::d2::circle_point_inside(point, get_position(), get_radius());
    }
    }
    return false;
  }

  bool shapes::shape_t::collides(const fan::vec2& point) const {
    return point_inside(point);
  }
#endif

  void shapes::shape_t::add_existing_sprite_sheet(sprite_sheet_id_t nr) {
    if (get_shape_type() == fan::graphics::shapes::shape_type_t::sprite) {
      auto& sprite_sheet = fan::graphics::get_sprite_sheet(nr);

      g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
        if constexpr (requires { props.sprite_sheet_data.shape_sprite_sheets; }) {
          props.sprite_sheet_data.shape_sprite_sheets = fan::graphics::add_existing_sprite_sheet_shape(nr, props.sprite_sheet_data.shape_sprite_sheets, sprite_sheet);
          props.sprite_sheet_data.current_sprite_sheet = fan::graphics::shape_sprite_sheets()[props.sprite_sheet_data.shape_sprite_sheets].back();
        }
      });
      if (get_visual_id().iic()) {
        return;
      }

      auto& ri = shape_get_ri(sprite);
      ri.sprite_sheet_data.shape_sprite_sheets = fan::graphics::add_existing_sprite_sheet_shape(nr, ri.sprite_sheet_data.shape_sprite_sheets, sprite_sheet);
      ri.sprite_sheet_data.current_sprite_sheet = fan::graphics::shape_sprite_sheets()[ri.sprite_sheet_data.shape_sprite_sheets].back();
    }
    else {
      fan::throw_error("Unimplemented for this shape");
    }
  }

  bool shapes::shape_t::is_sprite_sheet_finished() const {
    return is_sprite_sheet_finished(get_current_sprite_sheet_id());
  }
  bool shapes::shape_t::is_sprite_sheet_finished(sprite_sheet_id_t nr) const {
    if (get_visual_id().iic()) {
      return true;
    }
    auto& sprite_sheet = fan::graphics::get_sprite_sheet(nr);
    auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
    fan::graphics::sprite_sheet_data_t& sheet_data = ri.sprite_sheet_data;
    return sheet_data.current_frame == (int)sprite_sheet.selected_frames.size() - 1;
  }
  
  int shapes::shape_t::get_current_sprite_sheet_last_frame_index() const {
    const auto& sheet = get_current_sprite_sheet();
    return sheet.selected_frames[sheet.selected_frames.size() - 1];
  }
  void shapes::shape_t::finish_current_sprite_sheet() {
    set_current_sprite_sheet_frame(get_current_sprite_sheet_last_frame_index());
  }
  void shapes::shape_t::set_sprite_sheet_loop(sprite_sheet_id_t nr, bool flag) {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        auto& shape_sheets = fan::graphics::shape_sprite_sheets()[props.sprite_sheet_data.shape_sprite_sheets];

        for (auto& sheet_id : shape_sheets) {
          if (sheet_id == nr) {
            sprite_sheet_id_t new_nr = ss_counter()++;
            all_sprite_sheets()[new_nr] = all_sprite_sheets()[nr];
            all_sprite_sheets()[new_nr].loop = flag;

            sheet_id = new_nr;

            auto& sheet = all_sprite_sheets()[new_nr];
            ss_lookup()[{props.sprite_sheet_data.shape_sprite_sheets, sheet.name}] = new_nr;

            if (props.sprite_sheet_data.current_sprite_sheet == nr) {
              props.sprite_sheet_data.current_sprite_sheet = new_nr;
            }

            break;
          }
        }
      }
    });
  }
  void fan::graphics::shapes::shape_t::reset_current_sprite_sheet_frame() {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        props.sprite_sheet_data.previous_frame = props.sprite_sheet_data.current_frame;
        props.sprite_sheet_data.current_frame = 0;
        if (!get_visual_id().iic()) {
          auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
          ri.sprite_sheet_data.previous_frame = props.sprite_sheet_data.previous_frame;
          ri.sprite_sheet_data.current_frame = 0;
        }
      }
    });
  }
  void fan::graphics::shapes::shape_t::reset_current_sprite_sheet() {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        props.sprite_sheet_data.previous_frame = props.sprite_sheet_data.current_frame;
        props.sprite_sheet_data.current_frame = 0;
        props.sprite_sheet_data.frame_accumulator = 0.f;
        if (!get_visual_id().iic()) {
          auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
          ri.sprite_sheet_data.previous_frame = props.sprite_sheet_data.previous_frame;
          ri.sprite_sheet_data = props.sprite_sheet_data;
        }
      }
    });
  }

  void fan::graphics::shapes::shape_t::set_sprite_sheet_next_frame(int advance) {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        auto found = fan::graphics::all_sprite_sheets().find(props.sprite_sheet_data.current_sprite_sheet);
        if (found == fan::graphics::all_sprite_sheets().end()) {
          fan::throw_error("current_sprite_sheet not found");
        }
        auto& sheet_data = props.sprite_sheet_data;
        auto& sprite_sheet = found->second;

        int frame_count = sprite_sheet.selected_frames.size();

        sheet_data.previous_frame = sheet_data.current_frame;

        sheet_data.current_frame = (sheet_data.current_frame + advance);

        if (sprite_sheet.loop) {
          sheet_data.current_frame %= frame_count;
        }
        else {
          sheet_data.current_frame = std::min(sheet_data.current_frame, frame_count - 1);
        }

        if (get_visual_id().iic()) {
          return;
        }
        fan::vec2 sign = get_image_sign();
        fan::vec2i8 new_sign = {
          (std::int8_t)fan::math::sgn(sign.x),
          (std::int8_t)fan::math::sgn(sign.y)
        };

        if (sprite_sheet.selected_frames.empty()) {
          return;
        }
        int actual_frame = sprite_sheet.selected_frames[sheet_data.current_frame];
        int total_frames = 0;
        for (auto& img : sprite_sheet.images) {
          total_frames += img.hframes * img.vframes;
        }
        actual_frame = std::min(actual_frame, total_frames - 1);
        int image_index = 0;
        frame_count = 0;
        for (int i = 0; i < sprite_sheet.images.size(); ++i) {
          int frames_in_this_image =
            sprite_sheet.images[i].hframes * sprite_sheet.images[i].vframes;
          if (actual_frame < frame_count + frames_in_this_image) {
            image_index = i;
            break;
          }
          frame_count += frames_in_this_image;
        }
        int local_frame = actual_frame - frame_count;
        auto& current_image = sprite_sheet.images[image_index];
        bool image_changed = get_image() != current_image.image;
        if (image_changed) {
          set_image(current_image.image);
        }
        fan::vec2 image_size = get_image().get_size();
        if (image_size.x > 0 && image_size.y > 0) {
          fan::vec2 frame_pixel_size = image_size / fan::vec2(current_image.hframes, current_image.vframes);
          f32_t aspect = frame_pixel_size.x / frame_pixel_size.y;
          fan::vec2 size = get_size();
          size.x = size.y * aspect;
          set_size(size);
        }
        fan::vec2 tc_size = {
          1.0 / current_image.hframes,
          1.0 / current_image.vframes
        };
        int frame_x = local_frame % current_image.hframes;
        int frame_y = local_frame / current_image.hframes;

        fan::vec2 pos = {
          frame_x * tc_size.x,
          frame_y * tc_size.y
        };
        fan::vec2 tc_abs = tc_size.abs();
        fan::vec2 pos_clamped = pos;
        if (new_sign.x < 0) {
          pos_clamped.x = 1.0f - (pos.x + tc_abs.x);
          pos_clamped.x = 1.0f - pos_clamped.x;
        }
        if (new_sign.y < 0) {
          pos_clamped.y += tc_abs.y;
          pos_clamped.y = fan::math::clamp(pos_clamped.y, 0.0f, 1.0f - tc_abs.y);
        }

        set_tc_position(pos_clamped);
        set_tc_size(tc_size * fan::vec2(new_sign));
        auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
        ri.sprite_sheet_data = sheet_data;
      }
    });
  }

  void shapes::shape_t::set_sprite_sheet_start() {
    set_sprite_sheet_next_frame(0);
  }

  sprite_sheet_shape_id_t shapes::shape_t::get_shape_sprite_sheet_id() const {
    sprite_sheet_shape_id_t sheet;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data.shape_sprite_sheets; }) {
        sheet = props.sprite_sheet_data.shape_sprite_sheets;
      }
    });
    return sheet;
  }

  std::unordered_map<std::string, fan::graphics::sprite_sheet_id_t> shapes::shape_t::get_sprite_sheets() const {
    std::unordered_map<std::string, fan::graphics::sprite_sheet_id_t> result;

    for (auto& sprite_sheet_ids : fan::graphics::shape_sprite_sheets()[get_shape_sprite_sheet_id()]) {
      auto& sheet = fan::graphics::all_sprite_sheets()[sprite_sheet_ids];
      result[sheet.name] = sprite_sheet_ids;
    }
    return result;
  }

  void shapes::shape_t::set_sprite_sheet_fps(f32_t fps) {
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::sprite) {
      fan::throw_error("unimplemented for this shape");
    }

    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        auto current_sheet = props.sprite_sheet_data.current_sprite_sheet;
        if (current_sheet) {
          all_sprite_sheets()[current_sheet].fps = fps;
        }

        // Only modify sprite sheets belonging to THIS shape
        auto& shape_sheets = shape_sprite_sheets()[props.sprite_sheet_data.shape_sprite_sheets];
        for (auto& sprite_sheet_id : shape_sheets) {
          auto& sheet = all_sprite_sheets()[sprite_sheet_id];
          sheet.fps = fps;
        }
      }
    });
  }

  bool shapes::shape_t::has_sprite_sheet() {
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::sprite) {
      return false;
    }
    auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
    fan::graphics::sprite_sheet_data_t& sheet_data = ri.sprite_sheet_data;
    return sheet_data.frame_update_nr.iic() == false;
  }

  void shapes::shape_t::set_sprite_sheet_frames(std::uint32_t image_index, int horizontal_frames, int vertical_frames) {
    if (get_shape_type() == fan::graphics::shapes::shape_type_t::sprite) {
      auto& current_sheet = get_sprite_sheet();
      current_sheet.images[image_index].hframes = horizontal_frames;
      current_sheet.images[image_index].vframes = vertical_frames;
      play_sprite_sheet();
    }
    else {
      fan::throw_error("Unimplemented for this shape");
    }
  }

  sprite_sheet_id_t& shapes::shape_t::get_current_sprite_sheet_id() const {
    sprite_sheet_id_t* ptr = 0;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data.current_sprite_sheet; }) {
        ptr = &props.sprite_sheet_data.current_sprite_sheet;
      }
    });
    return *ptr;
  }

  bool shapes::shape_t::sprite_sheet_on(const std::string& name, int frame_index) {
    auto cur_frame = get_current_sprite_sheet_frame();
    return cur_frame == frame_index && name == get_current_sprite_sheet().name;
  }

  bool shapes::shape_t::sprite_sheet_on(const std::string& name, const std::initializer_list<int>& arr) {
    auto cur_frame = get_current_sprite_sheet_frame();
    bool str_eq = name == get_current_sprite_sheet().name;
    for (auto& i : arr) {
      if (cur_frame == i && str_eq) {
        return true;
      }
    }
    return false;
  }

  bool shapes::shape_t::sprite_sheet_crossed(const std::string& name, int frame_index) {
    if (name != get_current_sprite_sheet().name) {
      return false;
    }

    int prev = 0;
    int curr = 0;

    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        prev = props.sprite_sheet_data.previous_frame;
        curr = props.sprite_sheet_data.current_frame;
      }
    });
    return prev < frame_index && curr >= frame_index;
  }

  void shapes::shape_t::set_current_sprite_sheet_id(sprite_sheet_id_t sprite_sheet_id) {
  #if FAN_DEBUG >= fan_debug_medium
    if (!sprite_sheet_id) {
      fan::throw_error("invalid sprite_sheet id");
    }
  #endif

    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        props.sprite_sheet_data.previous_frame = props.sprite_sheet_data.current_frame;
        props.sprite_sheet_data.current_frame = 0;
      }
    });

    get_current_sprite_sheet_id() = sprite_sheet_id;
  }


  sprite_sheet_t& shapes::shape_t::get_current_sprite_sheet() const {
    auto found = all_sprite_sheets().find(get_current_sprite_sheet_id());
    #if FAN_DEBUG >= fan_debug_medium
    if (found == all_sprite_sheets().end()) {
      fan::throw_error("sprite_sheet not found");
    }
    #endif
    return found->second;
  }
  int shapes::shape_t::get_previous_sprite_sheet_frame() const {
    int prev_frame = 0;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        prev_frame = props.sprite_sheet_data.previous_frame;
      }
    });
    return prev_frame;
  }
  int shapes::shape_t::get_current_sprite_sheet_frame() const {
    int frame = 0;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        frame = props.sprite_sheet_data.current_frame;
      }
    });
    return frame;
  }
  void shapes::shape_t::set_current_sprite_sheet_frame(int frame_id) {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        props.sprite_sheet_data.current_frame = frame_id;
        if (!get_visual_id().iic()) {
          auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
          ri.sprite_sheet_data.current_frame = frame_id;
        }
      }
    });
  }
  void shapes::shape_t::set_random_sprite_sheet_frame() {
    int n = get_current_sprite_sheet_frame_count();
    if (n == 0) return;
    set_current_sprite_sheet_frame(fan::random::value(0, n));
  }
  int shapes::shape_t::get_current_sprite_sheet_frame_count() {
    int count = 0;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data.current_sprite_sheet; }) {
        count = get_current_sprite_sheet().selected_frames.size();
      }
    });
    return count;
  }

  sprite_sheet_t* shapes::shape_t::get_sprite_sheet(const std::string& name) {
    sprite_sheet_t* sheet = nullptr;
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        auto found = ss_lookup().find({props.sprite_sheet_data.shape_sprite_sheets, name});
        if (found == ss_lookup().end()) {
          fan::throw_error("sprite_sheet not found:", name);
        }
        else {
          auto found2 = all_sprite_sheets().find(found->second);
          if (found2 == all_sprite_sheets().end()) {
            fan::throw_error("sprite_sheet not found:", name);
          }
          else {
            sheet = &found2->second;
          }
        }
      }
    });
    return sheet;
  }

  void shapes::shape_t::uv_scroll(fan::vec2i8 direction, f32_t speed) {
    auto dt = fan::graphics::get_window().m_delta_time;
    set_tc_position(get_tc_position() + direction * speed * dt);
  }
  void shapes::shape_t::uv_uniform_scroll(fan::vec2i8 direction, f32_t speed) {
    auto offset = std::fmod(fan::time::seconds() * speed, 1.0);
    set_tc_position(direction * offset);
  }

  void shapes::shape_t::set_light_position(const fan::vec3& new_pos) {
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::shadow) {
      fan::throw_error("invalid function call for current shape");
    }
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.light_position; }) {
        props.light_position = new_pos;
      }
    });
    auto* vi = reinterpret_cast<shadow_t::vi_t*>(GetRenderData(fan::graphics::g_shapes->shaper));
    if (!vi) {
      return;
    }
    vi->light_position = new_pos;
    auto vid = get_visual_id();
    if (!vid.iic()) {
      auto& sldata = fan::graphics::g_shapes->shaper.ShapeList[vid];
      fan::graphics::g_shapes->shaper.ElementIsPartiallyEdited(
        sldata.sti, sldata.blid, sldata.ElementIndex,
        offsetof(shadow_t::vi_t, light_position),
        sizeof(shadow_t::vi_t::light_position)
      );
    }
  }

  void shapes::shape_t::set_light_radius(f32_t radius) {
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::shadow) {
      fan::throw_error("invalid function call for current shape");
    }

    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.light_radius; }) {
        props.light_radius = radius;
      }
    });
    auto* vi = reinterpret_cast<shadow_t::vi_t*>(GetRenderData(fan::graphics::g_shapes->shaper));
    if (!vi) {
      return;
    }
    vi->light_radius = radius;
    auto vid = get_visual_id();
    if (!vid.iic()) {
      auto& sldata = fan::graphics::g_shapes->shaper.ShapeList[vid];
      fan::graphics::g_shapes->shaper.ElementIsPartiallyEdited(
        sldata.sti, sldata.blid, sldata.ElementIndex,
        offsetof(shadow_t::vi_t, light_radius),
        sizeof(shadow_t::vi_t::light_radius)
      );
    }
  }

  // for line
  void shapes::shape_t::set_thickness(f32_t new_thickness) {
  #if FAN_DEBUG >= 3
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::line) {
      fan::throw_error("Invalid function call 'set_thickness', shape was not line");
    }
  #endif
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.thickness; }) {
        props.thickness = new_thickness;
      }
    });

    if (get_visual_id().iic()) {
      return;
    }

    ((line_t::vi_t*)GetRenderData(fan::graphics::g_shapes->shaper))->thickness = new_thickness;
    auto& data = g_shapes->shaper.ShapeList[get_visual_id()];
    g_shapes->shaper.ElementIsPartiallyEdited(
      data.sti,
      data.blid,
      data.ElementIndex,
      fan::member_offset(&line_t::vi_t::thickness),
      sizeof(line_t::vi_t::thickness)
    );
  }

  void shapes::shape_t::apply_floating_motion(f32_t time, f32_t amplitude, f32_t speed, f32_t phase) {
    fan::throw_error("time todo");
    f32_t y = std::sin(time * speed + phase) * amplitude;
    set_y(y);
  } // shape_t

  void shapes::shape_t::start_particles(f32_t start_offset) {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.loop_enabled_time; }) {
        props.loop_enabled_time = 0.f; // negate the offset to travel to future
        props.loop_disabled_time = -1.f;
        if constexpr (requires { props.begin_time; }) {
          props.begin_time = fan::time::now();
        }
      }
    });
    if (get_visual_id().iic()) {
      return;
    }
    auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)
      GetData(fan::graphics::g_shapes->shaper);
    ri.loop_enabled_time = 0.f;  // negate the offset to travel to future
    ri.loop_disabled_time = -1.f;
    ri.begin_time = fan::time::now();
    for_each_child([](shape_t& child) { child.start_particles(); });
  }

  void shapes::shape_t::stop_particles() {
    g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
      if constexpr (requires { props.loop_disabled_time; }) {
        props.loop_disabled_time = fan::time::now() / 1e9;
      }
    });
    if (get_visual_id().iic()) {
      return;
    }
    auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)
      GetData(fan::graphics::g_shapes->shaper);
    ri.loop_disabled_time = fan::time::now() / 1e9;
    for_each_child([](shape_t& child) { child.stop_particles(); });
  }

  bool shapes::shape_t::get_lighting() const {
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::particles) {
      return false;
    }
    auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)
      GetData(fan::graphics::g_shapes->shaper);
    return ri.affected_by_lighting;
  }

  void shapes::shape_t::set_lighting(bool flag) {
    if (get_shape_type() != fan::graphics::shapes::shape_type_t::particles) {
      return;
    }
    auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)
      GetData(fan::graphics::g_shapes->shaper);
    ri.affected_by_lighting = flag;
    for_each_child([flag](shape_t& child) { child.set_lighting(flag); });
  }

  void apply_delta(shapes::shape_t& shape, const fan::vec2& delta) {
    fan::vec2 pos = shape.get_position();
    shape.set_position(pos + delta);
  }

  void apply_scaled_delta(shapes::shape_t& shape, const fan::vec2& target, const fan::vec2& scale) {
    fan::vec2 pos = shape.get_position();
    fan::vec2 delta = target - pos;
    if (scale >= 1.f || delta.length() < 0.001f) {
      shape.set_position(target);
      return;
    }
    shape.set_position(pos + delta * scale);
  }

  void shapes::shape_t::move_direction(const fan::vec2& direction, const fan::vec2& speed) {
    if (direction == fan::vec2(0)) {
      return;
    }
    f32_t dt = fan::graphics::get_window().m_delta_time;
    apply_delta(*this, direction.normalize() * speed * dt);
  }

  void shapes::shape_t::move_to_position(const fan::vec2& target, f32_t seconds) {
    if (seconds <= 0) {
      set_position(target);
      return;
    }
    f32_t dt = fan::graphics::get_window().m_delta_time;
    apply_scaled_delta(*this, target, dt / seconds);
  }

  void shapes::shape_t::move_towards(const fan::vec2& target, const fan::vec2& speed, const fan::vec2& image_orientation) {
    f32_t dt = fan::graphics::get_window().m_delta_time;
    fan::vec2 pos = get_position();
    fan::vec2 delta = target - pos;
    f32_t dist = delta.length();
    if (dist > 0.001f) {
      fan::vec2 sign = get_tc_size().sign();
      /* need only x? */
      if (std::abs(delta.x) > 0.001f) sign.x = fan::math::sgn(delta.x) * image_orientation.x;
    //  if (std::abs(delta.y) > 0.001f) sign.y = fan::math::sgn(delta.y) * image_orientation.y;
      set_image_sign(sign);
      apply_scaled_delta(*this, target, (speed * dt) / dist);
    }
  }

  fan::graphics::shader_t shapes::shape_t::get_shader() const {
    return fan::graphics::shapes::get_shape_functions()[get_shape_type()].get_shader(this);
  }
  void shapes::shape_t::set_shader(const fan::graphics::shader_t shader) {
    if (get_shader() == shader) {
      return;
    }
    fan::graphics::shapes::get_shape_functions()[get_shape_type()].set_shader(this, shader);
  }

  fan::graphics::shaper_t::ShapeRenderData_t* shapes::shape_t::GetRenderData(fan::graphics::shaper_t& shaper) const {
    if (iic() || get_visual_id().iic()) return nullptr;
    return static_cast<ShapeID_t*>(get_visual_shape())->GetRenderData(shaper);
  }
  fan::graphics::shaper_t::ShapeData_t* shapes::shape_t::GetData(fan::graphics::shaper_t& shaper) const {
    if (iic() || get_visual_id().iic()) return nullptr;
    return static_cast<ShapeID_t*>(get_visual_shape())->GetData(shaper);
  }

  shaper_t::ShapeTypes_t::nd_t& shapes::shape_t::get_shape_type_data() {
    return g_shapes->shaper.ShapeTypes[get_shape_type()];
  }

  std::uint8_t* shapes::shape_t::get_keys() {
    auto& vid = get_visual_id();
    if (vid.iic()) {
      return nullptr;
    }
    return g_shapes->shaper.GetKeys(vid);
  }
  shaper_t::KeyPackSize_t shapes::shape_t::get_keys_size() {
    auto& vid = get_visual_id();
    if (vid.iic()) {
      return 0;
    }
    return g_shapes->shaper.GetKeysSize(vid);
  }

  std::string_view shapes::shape_t::get_name() const {
    return fan::graphics::shape_names[get_shape_type()];
  }

  static shapes::shape_t make_shape_ret(shapes::shape_nr_t nri) {
    fan::graphics::shaper_t::ShapeID_t ret;
    ret.gint() = nri;
    return ret;
  }

  shapes::shape_t shapes::sprite_t::push_back(const properties_t& properties){
    bool uses_texture_pack = properties.texture_pack_unique_id.iic() == false && g_shapes->texture_pack;
    fan::graphics::texture_pack::ti_t ti;

    properties_t modified_props = properties;

    if(uses_texture_pack){
      uses_texture_pack = !g_shapes->texture_pack->qti((*g_shapes->texture_pack)[properties.texture_pack_unique_id].name, &ti);
      if(uses_texture_pack){
        auto& img = g_shapes->texture_pack->get_pixel_data(properties.texture_pack_unique_id).image;
        auto& img_data = image_get_data(img);
        ti.position /= img_data.size;
        ti.size /= img_data.size;
        modified_props.image = img;
        //modified_props.texture_pack_unique_id.sic();
      }
    }

    if(uses_texture_pack){
      modified_props.tc_position = ti.position;
      modified_props.tc_size = ti.size;
    }

    auto new_item = g_shapes->add_shape(fan::graphics::shape_type_t::sprite, modified_props);

    //g_shapes->visit_shape_draw_data(new_item.NRI, [&](auto& draw_data) {
    //  if constexpr (requires { draw_data.texture_pack_unique_id; }) {
    //    if (uses_texture_pack) {
    //      draw_data.texture_pack_unique_id = properties.texture_pack_unique_id;
    //    }
    //  }
    //});

    fan::graphics::shaper_t::ShapeID_t ret;
    ret.gint() = new_item.NRI;
    return ret;
  }

  shapes::shape_t shapes::unlit_sprite_t::push_back(const properties_t& properties) {
    bool uses_texture_pack = properties.texture_pack_unique_id.iic() == false &&
      g_shapes->texture_pack;

    fan::graphics::texture_pack::ti_t ti;

    if (uses_texture_pack) {
      uses_texture_pack = !g_shapes->texture_pack->qti(
        (*g_shapes->texture_pack)[properties.texture_pack_unique_id].name, &ti
      );

      if (uses_texture_pack) {
        auto img_size = g_shapes->texture_pack->get_pixel_data(
            properties.texture_pack_unique_id
        ).image.get_size();

        ti.position /= img_size;
        ti.size /= img_size;
      }
    }

    properties_t modified_props = properties;

    if (uses_texture_pack) {
      modified_props.tc_position = ti.position;
      modified_props.tc_size = ti.size;
    }

    auto new_item = g_shapes->add_shape(shape_type_t::unlit_sprite, modified_props);

    fan::graphics::shaper_t::ShapeID_t ret;
    ret.gint() = new_item.gint();
    shapes::shape_t sret = ret;

    auto& stored_props = sret.get_properties<properties_t>();

    if (uses_texture_pack) {
      stored_props.texture_pack_unique_id = properties.texture_pack_unique_id;
    }

    return sret;
  }


  shapes::shape_t shapes::particles_t::push_back(const properties_t& properties){
    properties_t modified_props = properties;
    modified_props.begin_time = fan::time::now();
    modified_props.loop_enabled_time = 0.f;
    modified_props.loop_disabled_time = -1.f;
    auto new_item = g_shapes->add_shape(fan::graphics::shape_type_t::particles, modified_props);
    fan::graphics::shaper_t::ShapeID_t ret;
    ret.gint() = new_item.NRI;
    return ret;
  }

  DEFINE_PUSH_BACK(light);
  DEFINE_PUSH_BACK(line);
  DEFINE_PUSH_BACK(rectangle);
  DEFINE_PUSH_BACK(text);
  DEFINE_PUSH_BACK(circle);
  DEFINE_PUSH_BACK(capsule);
  DEFINE_PUSH_BACK(polygon);
  DEFINE_PUSH_BACK(grid);
  DEFINE_PUSH_BACK(universal_image_renderer);
  DEFINE_PUSH_BACK(gradient);
  DEFINE_PUSH_BACK(shadow);
  DEFINE_PUSH_BACK(shader_shape);
  #if defined(FAN_3D)
    DEFINE_PUSH_BACK(rectangle3d);
    DEFINE_PUSH_BACK(line3d);
  #endif  // FAN_3D
#endif // FAN_2D
} // namespace fan::graphics

#if defined(FAN_2D)

void fan::graphics::shapes::shape_t::sprite_sheet_frame_update_cb(
  fan::graphics::shaper_t& shaper,
  fan::graphics::shapes::shape_t* shape
){
  g_shapes->visit_shape_draw_data(shape->NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data; }) {
      auto& sheet_data = props.sprite_sheet_data;
      
      if (props.sprite_sheet_data.current_sprite_sheet) {
        auto& sprite_sheet = all_sprite_sheets()[props.sprite_sheet_data.current_sprite_sheet];
        auto& selected_frames = sprite_sheet.selected_frames;
        
        if (selected_frames.empty()) {
          return;
        }

        f32_t dt = fan::graphics::get_window().m_delta_time;
        f32_t frame_duration = 1.0f / sprite_sheet.fps;
        
        sheet_data.frame_accumulator += dt;
        bool reached_last_frame = false;
        
        while (sheet_data.frame_accumulator >= frame_duration) {
          sheet_data.frame_accumulator -= frame_duration;
          const bool was_last_frame = sheet_data.current_frame == (int)selected_frames.size() - 1;
          shape->set_sprite_sheet_next_frame();
          if (!sprite_sheet.loop && sheet_data.current_frame == (int)selected_frames.size() - 1 &&
            (!was_last_frame || selected_frames.size() == 1)) {
            reached_last_frame = true;
          }
        }
        if (reached_last_frame) {
          sheet_data.just_finished = true;
        }

        if (!shape->get_visual_id().iic()) {
          auto& ri = *(sprite_t::ri_t*)shape->GetData(shaper);
          ri.sprite_sheet_data = sheet_data;
          props.sprite_sheet_data = ri.sprite_sheet_data;
        }
      }
    }
  });
}

fan::graphics::sprite_sheet_data_t& fan::graphics::shapes::shape_t::get_sprite_sheet_data() {
  fan::graphics::sprite_sheet_data_t* data = nullptr;
  g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data; }) {
      data = &props.sprite_sheet_data;
    }
  });
  return *data;
}

fan::graphics::sprite_sheet_t& fan::graphics::shapes::shape_t::get_sprite_sheet() {
  fan::graphics::sprite_sheet_t* result = nullptr;
  g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data.current_sprite_sheet; }) {
      result = &::fan::graphics::get_sprite_sheet(props.sprite_sheet_data.current_sprite_sheet);
    }
  });
  if (!result) {
    fan::throw_error("sprite_sheet not available for this shape");
  }
  return *result;
}

void fan::graphics::shapes::shape_t::play_sprite_sheet(){
  fan::graphics::sprite_sheet_data_t* sheet_data = 0;
  g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data; }) {
      props.sprite_sheet_data.start_sprite_sheet = true;
      props.sprite_sheet_data.frame_accumulator = 0.f;
      props.sprite_sheet_data.previous_frame = 0;
      props.sprite_sheet_data.current_frame = 0;
      props.sprite_sheet_data.just_finished = false;
      sheet_data = &props.sprite_sheet_data;
    }
  });

  set_sprite_sheet_next_frame(0);

  if (sheet_data->frame_update_nr) {
    fan::graphics::ctx().update_callback->unlrec(sheet_data->frame_update_nr);
  }

  sheet_data->frame_update_nr = fan::graphics::ctx().update_callback->NewNodeLast();

  (*fan::graphics::ctx().update_callback)[sheet_data->frame_update_nr] = [nr = NRI](void* ptr) {
    sprite_sheet_frame_update_cb(g_shapes->shaper, (fan::graphics::shapes::shape_t*)&nr);
  };
}

void fan::graphics::shapes::shape_t::play_sprite_sheet(const std::string& sprite_sheet_name) {
  set_sprite_sheet(sprite_sheet_name);
  play_sprite_sheet();
}

void fan::graphics::shapes::shape_t::stop_sprite_sheet() {
  g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data; }) {
      auto& sheet_data = props.sprite_sheet_data;
      props.sprite_sheet_data.start_sprite_sheet = false;
      if (sheet_data.frame_update_nr) {
        fan::graphics::ctx().update_callback->unlrec(sheet_data.frame_update_nr);
        sheet_data.frame_update_nr.sic();
      }
      if (!get_visual_id().iic()) {
        auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
        ri.sprite_sheet_data = sheet_data;
      }
    }
  });
}

void fan::graphics::shapes::shape_t::play_sprite_sheet_once(const std::string& sprite_sheet_name) {
  auto* original_sheet = get_sprite_sheet(sprite_sheet_name);
  if (!original_sheet) {
    return;
  }
  
  sprite_sheet_t sheet_copy = *original_sheet;
  sheet_copy.loop = false;
  
  set_sprite_sheet(sheet_copy);
  set_current_sprite_sheet_frame(0);
}

void fan::graphics::shapes::shape_t::set_sprite_sheet(const std::string& name) {
  set_sprite_sheet(*get_sprite_sheet(name));
}

void fan::graphics::shapes::shape_t::set_sprite_sheet(const fan::graphics::sprite_sheet_t& sprite_sheet) {
  if (get_shape_type() != fan::graphics::shapes::shape_type_t::sprite) {
    fan::throw_error("unimplemented for this shape");
  }
  
  g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data.shape_sprite_sheets; }) {
      sprite_sheet_id_t new_sheet_id = ss_counter()++;
      all_sprite_sheets()[new_sheet_id] = sprite_sheet;
      
      props.sprite_sheet_data.current_sprite_sheet = new_sheet_id;
      
      auto& shape_sheets = shape_sprite_sheets()[props.sprite_sheet_data.shape_sprite_sheets];
      auto it = std::find(shape_sheets.begin(), shape_sheets.end(), new_sheet_id);
      if (it == shape_sheets.end()) {
        shape_sheets.push_back(new_sheet_id);
      }
      
      ss_lookup()[{props.sprite_sheet_data.shape_sprite_sheets, sprite_sheet.name}] = new_sheet_id;
    }
  });
  play_sprite_sheet();
}

void fan::graphics::shapes::shape_t::add_sprite_sheet(const fan::graphics::sprite_sheet_t& sprite_sheet) {
  if (get_shape_type() != fan::graphics::shapes::shape_type_t::sprite) {
    fan::throw_error("unimplemented for this shape");
  }
  g_shapes->visit_shape_draw_data(NRI, [&](auto& props) {
    if constexpr (requires { props.sprite_sheet_data.shape_sprite_sheets; }) {
      props.sprite_sheet_data.shape_sprite_sheets = add_shape_sprite_sheet(props.sprite_sheet_data.shape_sprite_sheets, sprite_sheet);
      props.sprite_sheet_data.current_sprite_sheet = shape_sprite_sheets()[props.sprite_sheet_data.shape_sprite_sheets].back();
      if (!get_visual_id().iic()) {
        auto& ri = *(sprite_t::ri_t*)GetData(fan::graphics::g_shapes->shaper);
        ri.sprite_sheet_data.shape_sprite_sheets = props.sprite_sheet_data.shape_sprite_sheets;
        ri.sprite_sheet_data.current_sprite_sheet = props.sprite_sheet_data.current_sprite_sheet;
      }
    }
  });
  play_sprite_sheet();
}

void* fan::graphics::shapes::shape_t::get_shape_data_impl(std::uint16_t shape_type) const {
  void* result = nullptr;
  g_shapes->visit_shape_draw_data(NRI, [&]<typename props_t>(props_t& props) {
    result = &props;
  });
  return result;
}

void fan::graphics::shapes::shape_t::get_vram_data_impl(void* dst, std::size_t size, std::size_t offset) const {
  auto& s = fan::graphics::g_shapes->shaper.ShapeList[get_visual_id()];
  auto& st = fan::graphics::g_shapes->shaper.ShapeTypes[s.sti];
  auto& vk = st.renderer.vk;
  auto& context = *static_cast<fan::vulkan::context_t*>(static_cast<void*>(fan::graphics::ctx()));
  std::memcpy(dst, vk.shape_data.data[context.current_frame] + offset, size);
}

namespace fan::graphics {

  void shapes::shape_t::add_child(const shape_t& child) {
    if (!*this || !child) {
      return;
    }

    fan::vec3 local_pos = child.get_position() - get_position();
    f32_t c = std::cos(-get_angle().z);
    f32_t s = std::sin(-get_angle().z);

    fan::vec2 p_size = get_size();
    if (p_size.x == 0) p_size.x = 1;
    if (p_size.y == 0) p_size.y = 1;

    fan::vec3 neutral_pos{
      local_pos.x * c - local_pos.y * s,
      local_pos.x * s + local_pos.y * c,
      local_pos.z
    };
    neutral_pos.x /= p_size.x;
    neutral_pos.y /= p_size.y;

    auto& v = get_shape_hierarchy()[NRI];
    v.push_back({
      child.gint(),
      neutral_pos, 
      child.get_size() / get_size(), 
      child.get_angle() - get_angle()
    });
    get_has_parent()[child.gint()] = NRI;
  }

  void shapes::shape_t::add_child(shape_t&& child) {
    auto nri = child.gint();
    add_child(static_cast<const shape_t&>(child));
    child.sic();
  }

  void shapes::shape_t::add_children(std::span<const shape_t> children) {
    for (const auto& child : children) {
      add_child(child);
    }
  }

  void shapes::shape_t::remove_from_parent() {
    auto it = get_has_parent().find(NRI);
    if (it == get_has_parent().end()) return;

    auto p_nri = it->second;
    std::erase_if(get_shape_hierarchy()[p_nri], [&](const child_node_t& c) {
      return c.shape == NRI;
    });
    get_has_parent().erase(it);
  }

  void shapes::shape_t::remove_children(std::span<const shape_t> children) {
    auto it = get_shape_hierarchy().find(NRI);
    if (it != get_shape_hierarchy().end()) {
      std::erase_if(it->second, [&](const child_node_t& c) {
        for (const auto& target : children) {
          if (c.shape == target.NRI) {
            get_has_parent().erase(c.shape);
            return true;
          }
        }
        return false;
      });
    }
  }

  static void recursive_remove_children(shape_nr_t parent_nri) {
    auto it = get_shape_hierarchy().find(parent_nri);
    if (it == get_shape_hierarchy().end()) return;
    for (const auto& c : it->second) {
      recursive_remove_children(c.shape);
      get_has_parent().erase(c.shape);
      g_shapes->remove_shape(c.shape);
    }
    get_shape_hierarchy().erase(it);
  }

  void shapes::shape_t::remove_all_children() {
    recursive_remove_children(NRI);
  }

  std::vector<fan::graphics::shapes::shape_t*> shapes::shape_t::get_children() const {
    std::vector<shape_t*> result;
    auto it = get_shape_hierarchy().find(NRI);
    if (it != get_shape_hierarchy().end()) {
      result.reserve(it->second.size());
      for (const auto& c : it->second) {
        if (c.shape != (decltype(c.shape))-1) {
          result.push_back((fan::graphics::shapes::shape_t*)&c.shape);
        }
      }
    }
    return result;
  }

  void shapes::shape_t::for_each_child(std::function<void(shape_t&)> callback) const {
    auto it = get_shape_hierarchy().find(NRI);
    if (it == get_shape_hierarchy().end()) return;

    for (auto& child_node : it->second) {
      fan::graphics::shaper_t::ShapeID_t cid;
      cid.NRI = child_node.shape;
      callback(*(shape_t*)&cid);
    }
  }

  void fan::graphics::shapes::update_children() {
    auto& all_funcs = get_shape_functions();
  
    for (auto& [p_nri, children] : get_shape_hierarchy()) {
      if (get_has_parent().contains(p_nri)) continue;

      fan::graphics::shaper_t::ShapeID_t p_id;
      p_id.NRI = p_nri;
      auto* p_handle = (shape_t*)&p_id;

      fan::graphics::shapes::shape_ids_t::nr_t gid;
      gid.gint() = p_nri;

      auto& sd = shape_ids[gid];
      auto& funcs = all_funcs[sd.shape_type];

      update_node_recursive(
        p_nri, 
        funcs.get_position(p_handle), 
        funcs.get_size(p_handle), 
        funcs.get_angle(p_handle)
      );
    }
  }

  void fan::graphics::shapes::shape_t::set_attachment(
    const fan::graphics::shapes::shape_t& parent, 
    fan::vec2 facing, 
    f32_t depth_offset, 
    f32_t angle_offset) 
  {
    set_angle(fan::vec3(get_angle(), parent.get_angle().z + angle_offset));
    set_position((parent.get_position() + facing * (get_size() + parent.get_size()))
      .offset_z(depth_offset));
  }
} // namespace fan::graphics

#if defined(FAN_JSON)
namespace fan::graphics {
  bool shape_to_json(fan::graphics::shapes::shape_t& shape, fan::json* json) {
    fan::json& out = *json;
    switch (shape.get_shape_type()) {
    case fan::graphics::shapes::shape_type_t::light:
    {
      fan::graphics::shapes::light_t::properties_t defaults;
      out["shape"] = "light";
      SHAPE_JSON_EMIT(position);
      SHAPE_JSON_EMIT(parallax_factor);
      SHAPE_JSON_EMIT(size);
      SHAPE_JSON_EMIT(rotation_point);
      SHAPE_JSON_EMIT(color);
      SHAPE_JSON_EMIT(flags);
      SHAPE_JSON_EMIT(angle);
      
      {
        fan::graphics::shapes::light_t::properties_t defaults;
        if (shape.get_target_color() != defaults.target_color) out["target_color"] = shape.get_target_color();
        if (shape.get_variance_speed() != defaults.variance_speed) out["variance_speed"] = shape.get_variance_speed();
        if (shape.get_flicker_speed() != defaults.flicker_speed) out["flicker_speed"] = shape.get_flicker_speed();
        if (shape.get_flicker_min() != defaults.flicker_min) out["flicker_min"] = shape.get_flicker_min();
        if (shape.get_flicker_max() != defaults.flicker_max) out["flicker_max"] = shape.get_flicker_max();
        if (shape.get_ease_types() != defaults.ease_types) out["ease_types"] = shape.get_ease_types();
        if (shape.get_dynamic_flags() != defaults.dynamic_flags) out["dynamic_flags"] = shape.get_dynamic_flags();
      }
      break;
    }
    case fan::graphics::shapes::shape_type_t::line:
    {
      fan::graphics::shapes::line_t::properties_t defaults;
      out["shape"] = "line";
      SHAPE_JSON_EMIT(color);
      SHAPE_JSON_EMIT_CUSTOM("src", get_src, src);
      SHAPE_JSON_EMIT_CUSTOM("dst", get_dst, dst);
      break;
    }
    case fan::graphics::shapes::shape_type_t::rectangle:
    {
      fan::graphics::shapes::rectangle_t::properties_t defaults;
      out["shape"] = "rectangle";
      SHAPE_JSON_EMIT(position);
      SHAPE_JSON_EMIT(size);
      SHAPE_JSON_EMIT(rotation_point);
      SHAPE_JSON_EMIT(color);
      SHAPE_JSON_EMIT(outline_color);
      SHAPE_JSON_EMIT(angle);
      break;
    }
    case fan::graphics::shapes::shape_type_t::sprite:
    {
      fan::graphics::shapes::sprite_t::properties_t defaults;
      out["shape"] = "sprite";
      if (shape.get_position() != defaults.position) out["position"] = shape.get_position();
      if (shape.get_parallax_factor() != defaults.parallax_factor) out["parallax_factor"] = shape.get_parallax_factor();
      if (shape.get_size() != defaults.size) out["size"] = shape.get_size();
      if (shape.get_rotation_point() != defaults.rotation_point) out["rotation_point"] = shape.get_rotation_point();
      if (shape.get_color() != defaults.color) out["color"] = shape.get_color();
      if (shape.get_angle() != defaults.angle) out["angle"] = shape.get_angle();
      if (shape.get_flags() != defaults.flags) out["flags"] = shape.get_flags();
      if (shape.get_tc_position() != defaults.tc_position) out["tc_position"] = shape.get_tc_position();
      if (shape.get_tc_size() != defaults.tc_size) out["tc_size"] = shape.get_tc_size();
      g_shapes->visit_shape_draw_data(shape.NRI, [&]<typename T>(T & properties) {
        if constexpr (requires {
          properties.texture_pack_unique_id;
        }) {
          if constexpr (!std::is_same_v<T, fan::graphics::shapes::sprite_t::properties_t>) {
            return;
          }
          if (*fan::graphics::g_shapes->texture_pack && !properties.texture_pack_unique_id.iic()) {
            const auto& t = (*fan::graphics::g_shapes->texture_pack)[properties.texture_pack_unique_id];
            if (t.name.size()) {
              out["texture_pack_name"] = t.name;
            }
          }
          if (properties.sprite_sheet_data.shape_sprite_sheets) {
            fan::json sprite_sheet_array = fan::json::array();
            for (auto& sprite_sheet_ids : fan::graphics::shape_sprite_sheets()[properties.sprite_sheet_data.shape_sprite_sheets]) {
              sprite_sheet_array.push_back(sprite_sheet_ids.id);
            }
            if (sprite_sheet_array.empty() == false) {
              out["animations"] = sprite_sheet_array;
            }
          }
          fan::json images_array = fan::json::array();

          auto main_image = properties.image;
          auto img_json = fan::graphics::image_to_json(main_image);
          if (!img_json.empty()) {
            images_array.push_back(img_json);
          }

          auto images = properties.images;
          for (auto& image : images) {
            img_json = fan::graphics::image_to_json(image);
            if (!img_json.empty()) {
              images_array.push_back(img_json);
            }
          }

          if (!images_array.empty()) {
            out["images"] = images_array;
          }
        }
      });
      break;
    }
    case fan::graphics::shapes::shape_type_t::unlit_sprite:
    {
      fan::graphics::shapes::unlit_sprite_t::properties_t defaults;
      out["shape"] = "unlit_sprite";
      if (shape.get_position() != defaults.position) out["position"] = shape.get_position();
      if (shape.get_parallax_factor() != defaults.parallax_factor) out["parallax_factor"] = shape.get_parallax_factor();
      if (shape.get_size() != defaults.size) out["size"] = shape.get_size();
      if (shape.get_rotation_point() != defaults.rotation_point) out["rotation_point"] = shape.get_rotation_point();
      if (shape.get_color() != defaults.color) out["color"] = shape.get_color();
      if (shape.get_angle() != defaults.angle) out["angle"] = shape.get_angle();
      if (shape.get_flags() != defaults.flags) out["flags"] = shape.get_flags();
      if (shape.get_tc_position() != defaults.tc_position) out["tc_position"] = shape.get_tc_position();
      if (shape.get_tc_size() != defaults.tc_size) out["tc_size"] = shape.get_tc_size();
      if (*fan::graphics::g_shapes->texture_pack) {
        auto t = (*fan::graphics::g_shapes->texture_pack)[((fan::graphics::shapes::unlit_sprite_t::ri_t*)shape.GetData(fan::graphics::g_shapes->shaper))->texture_pack_unique_id];
        if (t.name.size()) {
          out["texture_pack_name"] = t.name;
        }
      }

      fan::json images_array = fan::json::array();

      auto main_image = shape.get_image();
      auto img_json = fan::graphics::image_to_json(main_image);
      if (!img_json.empty()) {
        images_array.push_back(img_json);
      }

      auto images = shape.get_images();
      for (auto& image : images) {
        img_json = fan::graphics::image_to_json(image);
        if (!img_json.empty()) {
          images_array.push_back(img_json);
        }
      }

      if (!images_array.empty()) {
        out["images"] = images_array;
      }

      break;
    }
    case fan::graphics::shapes::shape_type_t::text:
    {
      out["shape"] = "text";
      break;
    }
    case fan::graphics::shapes::shape_type_t::circle:
    {
      fan::graphics::shapes::circle_t::properties_t defaults;
      out["shape"] = "circle";
      SHAPE_JSON_EMIT(position);
      SHAPE_JSON_EMIT_CUSTOM("radius", get_radius, radius);
      SHAPE_JSON_EMIT(rotation_point);
      SHAPE_JSON_EMIT(color);
      SHAPE_JSON_EMIT(angle);
      break;
    }
    case fan::graphics::shapes::shape_type_t::grid:
    {
      fan::graphics::shapes::grid_t::properties_t defaults;
      out["shape"] = "grid";
      SHAPE_JSON_EMIT(position);
      SHAPE_JSON_EMIT(size);
      SHAPE_JSON_EMIT_CUSTOM("grid_size", get_grid_size, grid_size);
      SHAPE_JSON_EMIT(rotation_point);
      SHAPE_JSON_EMIT(color);
      SHAPE_JSON_EMIT(angle);
      break;
    }
    case fan::graphics::shapes::shape_type_t::particles:
    {
      fan::graphics::shapes::particles_t::properties_t defaults;
      auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)shape.GetData(fan::graphics::g_shapes->shaper);
      out["shape"] = "particles";

      if (ri.loop != defaults.loop) out["loop"] = ri.loop;
      if (ri.position != defaults.position) out["position"] = ri.position;
      if (ri.start_size != defaults.start_size) out["start_size"] = ri.start_size;
      if (ri.end_size != defaults.end_size) out["end_size"] = ri.end_size;
      if (ri.begin_color != defaults.begin_color) out["begin_color"] = ri.begin_color;
      if (ri.end_color != defaults.end_color) out["end_color"] = ri.end_color;
      if (ri.alive_time != defaults.alive_time) out["alive_time"] = ri.alive_time;
      if (ri.respawn_time != defaults.respawn_time) out["respawn_time"] = ri.respawn_time;
      if (ri.count != defaults.count) out["count"] = ri.count;
      if (ri.start_velocity != defaults.start_velocity) out["start_velocity"] = ri.start_velocity;
      if (ri.end_velocity != defaults.end_velocity) out["end_velocity"] = ri.end_velocity;
      if (ri.start_angle_velocity != defaults.start_angle_velocity) out["start_angle_velocity"] = ri.start_angle_velocity;
      if (ri.end_angle_velocity != defaults.end_angle_velocity) out["end_angle_velocity"] = ri.end_angle_velocity;
      if (ri.begin_angle != defaults.begin_angle) out["begin_angle"] = ri.begin_angle;
      if (ri.end_angle != defaults.end_angle) out["end_angle"] = ri.end_angle;
      if (ri.angle != defaults.angle) out["angle"] = ri.angle;
      if (ri.spawn_spacing != defaults.spawn_spacing) out["spawn_spacing"] = ri.spawn_spacing;
      if (ri.expansion_power != defaults.expansion_power) out["expansion_power"] = ri.expansion_power;
      if (ri.start_spread != defaults.start_spread) out["start_spread"] = ri.start_spread;
      if (ri.end_spread != defaults.end_spread) out["end_spread"] = ri.end_spread;
      if (ri.jitter_start != defaults.jitter_start) out["jitter_start"] = ri.jitter_start;
      if (ri.jitter_end != defaults.jitter_end) out["jitter_end"] = ri.jitter_end;
      if (ri.jitter_speed != defaults.jitter_speed) out["jitter_speed"] = ri.jitter_speed;
      if (ri.size_random_range != defaults.size_random_range) out["size_random_range"] = ri.size_random_range;
      if (ri.color_random_range != defaults.color_random_range) out["color_random_range"] = ri.color_random_range;
      if (ri.angle_random_range != defaults.angle_random_range) out["angle_random_range"] = ri.angle_random_range;
      if (ri.shape != defaults.shape) out["particle_shape"] = ri.shape;
      if (ri.affected_by_lighting != defaults.affected_by_lighting) out["affected_by_lighting"] = ri.affected_by_lighting;

      fan::graphics::image_t image = shape.get_image();
      if (image) {
        out.update(fan::graphics::image_to_json(image), true);
      }
      break;
    }
    default:
    {
      fan::throw_error("unimplemented shape. got:" + std::string(shape_names[shape.get_shape_type()]));
    }
    }
    return false;
  }
  bool json_to_shape(const fan::json& in, fan::graphics::shapes::shape_t* shape, const std::source_location& callers_path) {
    if (!in.contains("shape")) {
      return false;
    }
    std::string shape_type = in["shape"];
    switch (fan::get_hash(shape_type.c_str())) {
    case fan::get_hash("rectangle"):
    {
      fan::graphics::shapes::rectangle_t::properties_t p;
      SHAPE_JSON_GET(position);
      SHAPE_JSON_GET(size);
      SHAPE_JSON_GET(rotation_point);
      SHAPE_JSON_GET(color);
      SHAPE_JSON_GET(outline_color);
      SHAPE_JSON_GET(angle);
      *shape = p;
      break;
    }
    case fan::get_hash("light"):
    {
      fan::graphics::shapes::light_t::properties_t p;
      SHAPE_JSON_GET(position);
      SHAPE_JSON_GET(parallax_factor);
      SHAPE_JSON_GET(size);
      SHAPE_JSON_GET(rotation_point);
      SHAPE_JSON_GET(color);
      SHAPE_JSON_GET(flags);
      SHAPE_JSON_GET(angle);
      SHAPE_JSON_GET(target_color);
      SHAPE_JSON_GET(variance_speed);
      SHAPE_JSON_GET(flicker_speed);
      SHAPE_JSON_GET(flicker_min);
      SHAPE_JSON_GET(flicker_max);
      SHAPE_JSON_GET(ease_types);
      SHAPE_JSON_GET(dynamic_flags);
      *shape = p;
      break;
    }
    case fan::get_hash("line"):
    {
      fan::graphics::shapes::line_t::properties_t p;
      SHAPE_JSON_GET(color);
      SHAPE_JSON_GET(src);
      SHAPE_JSON_GET(dst);
      *shape = p;
      break;
    }
    case fan::get_hash("sprite"):
    {
      fan::graphics::shapes::sprite_t::properties_t p;
      p.blending = true;
      in.get_if("position", p.position);
      in.get_if("parallax_factor", p.parallax_factor);
      in.get_if("size", p.size);
      in.get_if("rotation_point", p.rotation_point);
      in.get_if("color", p.color);
      in.get_if("angle", p.angle);
      in.get_if("flags", p.flags);
      in.get_if("tc_position", p.tc_position);
      in.get_if("tc_size", p.tc_size);
      bool contains_animations = in.contains("animations");
      // load texture pack only if no sprite sheet animations
      // because sprite sheet animations use image for it
      if (contains_animations == false && in.contains("texture_pack_name") && *fan::graphics::g_shapes->texture_pack) {
        p.texture_pack_unique_id = (*fan::graphics::g_shapes->texture_pack)[in["texture_pack_name"]];
      }
      *shape = p;

      fan::graphics::image_load_properties_t lp;
      in.get_if("image_visual_output", lp.visual_output);
      in.get_if("image_format", lp.format);
      in.get_if("image_type", lp.type);
      in.get_if("image_min_filter", lp.min_filter);
      in.get_if("image_mag_filter", lp.mag_filter);
      if (in.contains("images") && in["images"].is_array()) {
        int i = 0;
        for (auto image_json : in["images"]) {
          // leaking (cache taking care of it)
          fan::graphics::image_t image = fan::graphics::json_to_image(image_json, callers_path);
          if (i == 0) {
            shape->set_image(image);
          }
          else {
            auto images = shape->get_images();
            if ((std::size_t)i < images.size()) {
              images[i] = image;
              shape->set_images(images);
            }
          }
          i++;
        }
      }

      if (contains_animations) {
        for (auto& item : in["animations"]) {
          std::uint32_t anim_id = item.get<std::uint32_t>();
          auto existing_animation = fan::graphics::get_sprite_sheet(anim_id);
          shape->add_existing_sprite_sheet(anim_id);
        }
      }

      break;
    }
    case fan::get_hash("unlit_sprite"):
    {
      fan::graphics::shapes::unlit_sprite_t::properties_t p;
      p.blending = true;
      in.get_if("position", p.position);
      in.get_if("parallax_factor", p.parallax_factor);
      in.get_if("size", p.size);
      in.get_if("rotation_point", p.rotation_point);
      in.get_if("color", p.color);
      in.get_if("angle", p.angle);
      in.get_if("flags", p.flags);
      in.get_if("tc_position", p.tc_position);
      in.get_if("tc_size", p.tc_size);
      if (in.contains("texture_pack_name") && *fan::graphics::g_shapes->texture_pack) {
        p.texture_pack_unique_id = (*fan::graphics::g_shapes->texture_pack)[in["texture_pack_name"]];
      }
      *shape = p;
      fan::graphics::image_load_properties_t lp;
      in.get_if("image_visual_output", lp.visual_output);
      in.get_if("image_format", lp.format);
      in.get_if("image_type", lp.type);
      in.get_if("image_min_filter", lp.min_filter);
      in.get_if("image_mag_filter", lp.mag_filter);

      if (in.contains("images") && in["images"].is_array()) {
        auto images_node = in["images"];
        for (std::size_t i = 0; i < images_node.size(); ++i) {
          auto image_json = images_node[i];
          if (!image_json.contains("image_path")) continue;

          auto path = image_json["image_path"];
          if (fan::io::file::exists(path.get<std::string>())) {
            fan::graphics::image_load_properties_t lp;

            image_json.get_if("image_visual_output", lp.visual_output);
            image_json.get_if("image_format", lp.format);
            image_json.get_if("image_type", lp.type);
            image_json.get_if("image_min_filter", lp.min_filter);
            image_json.get_if("image_mag_filter", lp.mag_filter);

            auto image = fan::graphics::ctx()->image_load_path_props(fan::graphics::ctx(), path, lp, callers_path);

            if (i == 0) {
              shape->set_image(image);
            }
            else {
              auto images = shape->get_images();
              if (i < images.size()) {
                images[i] = image;
                shape->set_images(images);
              }
            }
            (*fan::graphics::ctx().image_list)[image].image_path = path;
          }
        }
      }
      break;
    }
    case fan::get_hash("circle"):
    {
      fan::graphics::shapes::circle_t::properties_t p;
      SHAPE_JSON_GET(position);
      SHAPE_JSON_GET(radius);
      SHAPE_JSON_GET(rotation_point);
      SHAPE_JSON_GET(color);
      SHAPE_JSON_GET(angle);
      *shape = p;
      break;
    }
    case fan::get_hash("grid"):
    {
      fan::graphics::shapes::grid_t::properties_t p;
      SHAPE_JSON_GET(position);
      SHAPE_JSON_GET(size);
      SHAPE_JSON_GET(grid_size);
      SHAPE_JSON_GET(rotation_point);
      SHAPE_JSON_GET(color);
      SHAPE_JSON_GET(angle);
      *shape = p;
      break;
    }
    case fan::get_hash("particles"):
    {
      fan::graphics::shapes::particles_t::properties_t p;
      SHAPE_JSON_GET(loop);
      SHAPE_JSON_GET(position);
      SHAPE_JSON_GET(start_size);
      SHAPE_JSON_GET(end_size);
      SHAPE_JSON_GET(begin_color);
      SHAPE_JSON_GET(end_color);
      SHAPE_JSON_GET(alive_time);
      SHAPE_JSON_GET(respawn_time);
      SHAPE_JSON_GET(count);
      SHAPE_JSON_GET(start_velocity);
      SHAPE_JSON_GET(end_velocity);
      SHAPE_JSON_GET(start_angle_velocity);
      SHAPE_JSON_GET(end_angle_velocity);
      SHAPE_JSON_GET(begin_angle);
      SHAPE_JSON_GET(end_angle);
      SHAPE_JSON_GET(angle);
      SHAPE_JSON_GET(spawn_spacing);
      SHAPE_JSON_GET(expansion_power);
      SHAPE_JSON_GET(start_spread);
      SHAPE_JSON_GET(end_spread);
      SHAPE_JSON_GET(jitter_start);
      SHAPE_JSON_GET(jitter_end);
      SHAPE_JSON_GET(jitter_speed);
      SHAPE_JSON_GET(size_random_range);
      SHAPE_JSON_GET(color_random_range);
      SHAPE_JSON_GET(angle_random_range);
      in.get_if("particle_shape", p.shape);
      SHAPE_JSON_GET(affected_by_lighting);
      p.image = fan::graphics::json_to_image(in, callers_path);
      *shape = p;
      break;
    }
    default:
    {
      fan::throw_error("unimplemented shape");
    }
    }
    return false;
  }
  bool shape_serialize(fan::graphics::shapes::shape_t& shape, fan::json* out) {
    return shape_to_json(shape, out);
  }
}
#endif

#if defined(FAN_JSON)
static void write_sprite_fields(std::vector<std::uint8_t>& out, fan::graphics::shapes::shape_t& shape) {
  fan::write_to_vector(out, shape.get_position());
  fan::write_to_vector(out, shape.get_parallax_factor());
  fan::write_to_vector(out, shape.get_size());
  fan::write_to_vector(out, shape.get_rotation_point());
  fan::write_to_vector(out, shape.get_color());
  fan::write_to_vector(out, shape.get_angle());
  fan::write_to_vector(out, shape.get_flags());
  fan::write_to_vector(out, shape.get_image_data().image_path);
  fan::graphics::image_load_properties_t ilp = fan::graphics::ctx()->image_get_settings(
    fan::graphics::ctx(), shape.get_image());
  fan::write_to_vector(out, ilp.visual_output);
  fan::write_to_vector(out, ilp.format);
  fan::write_to_vector(out, ilp.type);
  fan::write_to_vector(out, ilp.min_filter);
  fan::write_to_vector(out, ilp.mag_filter);
  fan::write_to_vector(out, shape.get_tc_position());
  fan::write_to_vector(out, shape.get_tc_size());
}

template<typename props_t>
static auto read_sprite_fields(const std::vector<std::uint8_t>& in, std::size_t& offset,
  const std::source_location& callers_path)
{
  props_t p;
  p.position          = fan::vector_read_data<decltype(p.position)>(in, offset);
  p.parallax_factor   = fan::vector_read_data<decltype(p.parallax_factor)>(in, offset);
  p.size              = fan::vector_read_data<decltype(p.size)>(in, offset);
  p.rotation_point    = fan::vector_read_data<decltype(p.rotation_point)>(in, offset);
  p.color             = fan::vector_read_data<decltype(p.color)>(in, offset);
  p.angle             = fan::vector_read_data<decltype(p.angle)>(in, offset);
  p.flags             = fan::vector_read_data<decltype(p.flags)>(in, offset);
  std::string image_path = fan::vector_read_data<std::string>(in, offset);
  fan::graphics::image_load_properties_t ilp;
  ilp.visual_output   = fan::vector_read_data<decltype(ilp.visual_output)>(in, offset);
  ilp.format          = fan::vector_read_data<decltype(ilp.format)>(in, offset);
  ilp.type            = fan::vector_read_data<decltype(ilp.type)>(in, offset);
  ilp.min_filter      = fan::vector_read_data<decltype(ilp.min_filter)>(in, offset);
  ilp.mag_filter      = fan::vector_read_data<decltype(ilp.mag_filter)>(in, offset);
  p.tc_position       = fan::vector_read_data<decltype(p.tc_position)>(in, offset);
  p.tc_size           = fan::vector_read_data<decltype(p.tc_size)>(in, offset);
  return std::make_pair(p, image_path);
}
#endif

namespace fan::graphics {
  #if defined(FAN_JSON)
  bool shape_to_bin(fan::graphics::shapes::shape_t& shape, std::vector<std::uint8_t>* data) {
    std::vector<std::uint8_t>& out = *data;
    fan::write_to_vector(out, shape.get_shape_type());
    fan::write_to_vector(out, shape.gint());
    switch (shape.get_shape_type()) {
    case fan::graphics::shapes::shape_type_t::light: {
      fan::write_to_vector(out, shape.get_position());
      fan::write_to_vector(out, shape.get_parallax_factor());
      fan::write_to_vector(out, shape.get_size());
      fan::write_to_vector(out, shape.get_rotation_point());
      fan::write_to_vector(out, shape.get_color());
      fan::write_to_vector(out, shape.get_flags());
      fan::write_to_vector(out, shape.get_angle());
      
      fan::write_to_vector(out, shape.get_target_color());
      fan::write_to_vector(out, shape.get_variance_speed());
      fan::write_to_vector(out, shape.get_flicker_speed());
      fan::write_to_vector(out, shape.get_flicker_min());
      fan::write_to_vector(out, shape.get_flicker_max());
      fan::write_to_vector(out, shape.get_ease_types());
      fan::write_to_vector(out, shape.get_dynamic_flags());
      
      break;
    }
    case fan::graphics::shapes::shape_type_t::line: {
      fan::write_to_vector(out, shape.get_color());
      fan::write_to_vector(out, shape.get_src());
      fan::write_to_vector(out, shape.get_dst());
      break;
    }
    case fan::graphics::shapes::shape_type_t::rectangle: {
      fan::write_to_vector(out, shape.get_position());
      fan::write_to_vector(out, shape.get_size());
      fan::write_to_vector(out, shape.get_rotation_point());
      fan::write_to_vector(out, shape.get_color());
      fan::write_to_vector(out, shape.get_angle());
      break;
    }
    case fan::graphics::shapes::shape_type_t::sprite:
      write_sprite_fields(out, shape);
      break;
    case fan::graphics::shapes::shape_type_t::unlit_sprite:
      write_sprite_fields(out, shape);
      break;
    case fan::graphics::shapes::shape_type_t::circle: {
      fan::write_to_vector(out, shape.get_position());
      fan::write_to_vector(out, shape.get_radius());
      fan::write_to_vector(out, shape.get_rotation_point());
      fan::write_to_vector(out, shape.get_color());
      fan::write_to_vector(out, shape.get_angle());
      break;
    }
    case fan::graphics::shapes::shape_type_t::grid: {
      fan::write_to_vector(out, shape.get_position());
      fan::write_to_vector(out, shape.get_size());
      fan::write_to_vector(out, shape.get_grid_size());
      fan::write_to_vector(out, shape.get_rotation_point());
      fan::write_to_vector(out, shape.get_color());
      fan::write_to_vector(out, shape.get_angle());
      break;
    }
    case fan::graphics::shapes::shape_type_t::particles: {
      auto& ri = *(fan::graphics::shapes::particles_t::ri_t*)shape.GetData(fan::graphics::g_shapes->shaper);
      fan::write_to_vector(out, ri.position);

      fan::write_to_vector(out, ri.start_size);
      fan::write_to_vector(out, ri.end_size);

      fan::write_to_vector(out, ri.begin_color);
      fan::write_to_vector(out, ri.end_color);

      fan::write_to_vector(out, ri.begin_time);
      fan::write_to_vector(out, ri.alive_time);
      fan::write_to_vector(out, ri.respawn_time);
      fan::write_to_vector(out, ri.count);

      fan::write_to_vector(out, ri.start_velocity);
      fan::write_to_vector(out, ri.end_velocity);

      fan::write_to_vector(out, ri.start_angle_velocity);
      fan::write_to_vector(out, ri.end_angle_velocity);

      fan::write_to_vector(out, ri.begin_angle);
      fan::write_to_vector(out, ri.end_angle);
      fan::write_to_vector(out, ri.angle);

      fan::write_to_vector(out, ri.spawn_spacing);
      fan::write_to_vector(out, ri.expansion_power);

      fan::write_to_vector(out, ri.start_spread);
      fan::write_to_vector(out, ri.end_spread);

      fan::write_to_vector(out, ri.jitter_start);
      fan::write_to_vector(out, ri.jitter_end);
      fan::write_to_vector(out, ri.jitter_speed);

      fan::write_to_vector(out, ri.size_random_range);
      fan::write_to_vector(out, ri.color_random_range);
      fan::write_to_vector(out, ri.angle_random_range);

      fan::write_to_vector(out, ri.shape);
      fan::write_to_vector(out, ri.blending);
      fan::write_to_vector(out, ri.affected_by_lighting);
      break;
    }
    case fan::graphics::shapes::shape_type_t::light_end: {
      break;
    }
    default: {
      fan::throw_error("unimplemented shape");
    }
    }
    return false;
  }
  bool bin_to_shape(const std::vector<std::uint8_t>& in, fan::graphics::shapes::shape_t* shape, std::size_t& offset, const std::source_location& callers_path) {
    using sti_t = std::remove_reference_t<decltype(fan::graphics::shapes::shape_t().get_shape_type())>;
    using nr_t = std::remove_reference_t<decltype(fan::graphics::shapes::shape_t().gint())>;
    sti_t shape_type = fan::vector_read_data<sti_t>(in, offset);
    nr_t nri = fan::vector_read_data<nr_t>(in, offset);
    switch (shape_type) {
    case fan::graphics::shapes::shape_type_t::rectangle: {
      fan::graphics::shapes::rectangle_t::properties_t p;
      p.position = fan::vector_read_data<decltype(p.position)>(in, offset);
      p.size = fan::vector_read_data<decltype(p.size)>(in, offset);
      p.rotation_point = fan::vector_read_data<decltype(p.rotation_point)>(in, offset);
      p.color = fan::vector_read_data<decltype(p.color)>(in, offset);
      p.angle = fan::vector_read_data<decltype(p.angle)>(in, offset);
      p.outline_color = p.color;
      *shape = p;
      return false;
    }
    case fan::graphics::shapes::shape_type_t::light: {
      fan::graphics::shapes::light_t::properties_t p;
      p.position = fan::vector_read_data<decltype(p.position)>(in, offset);
      p.parallax_factor = fan::vector_read_data<decltype(p.parallax_factor)>(in, offset);
      p.size = fan::vector_read_data<decltype(p.size)>(in, offset);
      p.rotation_point = fan::vector_read_data<decltype(p.rotation_point)>(in, offset);
      p.color = fan::vector_read_data<decltype(p.color)>(in, offset);
      p.flags = fan::vector_read_data<decltype(p.flags)>(in, offset);
      p.angle = fan::vector_read_data<decltype(p.angle)>(in, offset);
      p.target_color = fan::vector_read_data<decltype(p.target_color)>(in, offset);
      p.variance_speed = fan::vector_read_data<decltype(p.variance_speed)>(in, offset);
      p.flicker_speed = fan::vector_read_data<decltype(p.flicker_speed)>(in, offset);
      p.flicker_min = fan::vector_read_data<decltype(p.flicker_min)>(in, offset);
      p.flicker_max = fan::vector_read_data<decltype(p.flicker_max)>(in, offset);
      p.ease_types = fan::vector_read_data<decltype(p.ease_types)>(in, offset);
      p.dynamic_flags = fan::vector_read_data<decltype(p.dynamic_flags)>(in, offset);
      *shape = p;
      break;
    }
    case fan::graphics::shapes::shape_type_t::line: {
      fan::graphics::shapes::line_t::properties_t p;
      p.color = fan::vector_read_data<decltype(p.color)>(in, offset);
      p.src = fan::vector_read_data<decltype(p.src)>(in, offset);
      p.dst = fan::vector_read_data<decltype(p.dst)>(in, offset);
      *shape = p;
      break;
    }
    case fan::graphics::shapes::shape_type_t::sprite: {
      auto [p, image_path] = read_sprite_fields<fan::graphics::shapes::sprite_t::properties_t>(in, offset, callers_path);
      *shape = p;
      if (image_path.size()) {
        shape->get_image_data().image_path = image_path;
        shape->set_image(fan::graphics::ctx()->image_load_path_props(fan::graphics::ctx(), image_path, {}, callers_path));
      }
      break;
    }
    case fan::graphics::shapes::shape_type_t::unlit_sprite: {
      auto [p, image_path] = read_sprite_fields<fan::graphics::shapes::unlit_sprite_t::properties_t>(in, offset, callers_path);
      *shape = p;
      if (image_path.size()) {
        shape->get_image_data().image_path = image_path;
        shape->set_image(fan::graphics::ctx()->image_load_path_props(fan::graphics::ctx(), image_path, {}, callers_path));
      }
      break;
    }
    case fan::graphics::shapes::shape_type_t::circle: {
      fan::graphics::shapes::circle_t::properties_t p;
      p.position = fan::vector_read_data<decltype(p.position)>(in, offset);
      p.radius = fan::vector_read_data<decltype(p.radius)>(in, offset);
      p.rotation_point = fan::vector_read_data<decltype(p.rotation_point)>(in, offset);
      p.color = fan::vector_read_data<decltype(p.color)>(in, offset);
      p.angle = fan::vector_read_data<decltype(p.angle)>(in, offset);
      *shape = p;
      break;
    }
    case fan::graphics::shapes::shape_type_t::grid: {
      fan::graphics::shapes::grid_t::properties_t p;
      p.position = fan::vector_read_data<decltype(p.position)>(in, offset);
      p.size = fan::vector_read_data<decltype(p.size)>(in, offset);
      p.grid_size = fan::vector_read_data<decltype(p.grid_size)>(in, offset);
      p.rotation_point = fan::vector_read_data<decltype(p.rotation_point)>(in, offset);
      p.color = fan::vector_read_data<decltype(p.color)>(in, offset);
      p.angle = fan::vector_read_data<decltype(p.angle)>(in, offset);
      *shape = p;
      break;
    }
    case fan::graphics::shapes::shape_type_t::particles: {
      fan::graphics::shapes::particles_t::properties_t p;
      p.position = fan::vector_read_data<decltype(p.position)>(in, offset);

      p.start_size = fan::vector_read_data<decltype(p.start_size)>(in, offset);
      p.end_size = fan::vector_read_data<decltype(p.end_size)>(in, offset);

      p.begin_color = fan::vector_read_data<decltype(p.begin_color)>(in, offset);
      p.end_color = fan::vector_read_data<decltype(p.end_color)>(in, offset);

      p.begin_time = fan::vector_read_data<decltype(p.begin_time)>(in, offset);
      p.alive_time = fan::vector_read_data<decltype(p.alive_time)>(in, offset);
      p.respawn_time = fan::vector_read_data<decltype(p.respawn_time)>(in, offset);
      p.count = fan::vector_read_data<decltype(p.count)>(in, offset);

      p.start_velocity = fan::vector_read_data<decltype(p.start_velocity)>(in, offset);
      p.end_velocity = fan::vector_read_data<decltype(p.end_velocity)>(in, offset);

      p.start_angle_velocity = fan::vector_read_data<decltype(p.start_angle_velocity)>(in, offset);
      p.end_angle_velocity = fan::vector_read_data<decltype(p.end_angle_velocity)>(in, offset);

      p.begin_angle = fan::vector_read_data<decltype(p.begin_angle)>(in, offset);
      p.end_angle = fan::vector_read_data<decltype(p.end_angle)>(in, offset);
      p.angle = fan::vector_read_data<decltype(p.angle)>(in, offset);

      p.spawn_spacing = fan::vector_read_data<decltype(p.spawn_spacing)>(in, offset);
      p.expansion_power = fan::vector_read_data<decltype(p.expansion_power)>(in, offset);

      p.start_spread = fan::vector_read_data<decltype(p.start_spread)>(in, offset);
      p.end_spread = fan::vector_read_data<decltype(p.end_spread)>(in, offset);

      p.jitter_start = fan::vector_read_data<decltype(p.jitter_start)>(in, offset);
      p.jitter_end = fan::vector_read_data<decltype(p.jitter_end)>(in, offset);
      p.jitter_speed = fan::vector_read_data<decltype(p.jitter_speed)>(in, offset);

      p.size_random_range = fan::vector_read_data<decltype(p.size_random_range)>(in, offset);
      p.color_random_range = fan::vector_read_data<decltype(p.color_random_range)>(in, offset);
      p.angle_random_range = fan::vector_read_data<decltype(p.angle_random_range)>(in, offset);

      p.shape = fan::vector_read_data<decltype(p.shape)>(in, offset);
      p.blending = fan::vector_read_data<decltype(p.blending)>(in, offset);
      p.affected_by_lighting = fan::vector_read_data<decltype(p.affected_by_lighting)>(in, offset);

      *shape = p;
      break;
    }
    case fan::graphics::shapes::shape_type_t::light_end: {
      return false;
    }
    default: {
      fan::throw_error("unimplemented");
    }
    }
    if (shape->gint() != nri) {
      fan::throw_error("");
    }
    return false;
  }

  bool shape_serialize(fan::graphics::shapes::shape_t& shape, std::vector<std::uint8_t>* out) {
    return shape_to_bin(shape, out);
  }
  bool shape_deserialize_t::iterate(const fan::json& json, fan::graphics::shapes::shape_t* shape, const std::source_location& callers_path) {
    if (init == false) {
      data.it = json.cbegin();
      init = true;
    }
    if (data.it == json.cend() || was_object) {
      return 0;
    }
    if (json.type() == fan::json::value_t::object) {
      current_json = &json;
      json_to_shape(json, shape, callers_path);
      was_object = true;
      return 1;
    }
    else {
      current_json = &(*data.it);
      json_to_shape(*data.it, shape, callers_path);
      ++data.it;
    }
    return 1;
  }
  bool shape_deserialize_t::iterate(const std::vector<std::uint8_t>& bin_data, fan::graphics::shapes::shape_t* shape) {
    if (bin_data.empty()) {
      return 0;
    }
    else if (data.offset >= bin_data.size()) {
      return 0;
    }
    bin_to_shape(bin_data, shape, data.offset);
    return 1;
  }
  fan::graphics::shapes::shape_t extract_single_shape(const fan::json& json_data, const std::source_location& callers_path) {
    fan::graphics::shapes::shape_t shape;
    fan::graphics::shape_deserialize_t iterator;
    if (json_data.contains("shapes")) {
      iterator.iterate(json_data["shapes"], &shape, callers_path);
    }
    else if (json_data.contains("shape")) {
      iterator.iterate(json_data, &shape, callers_path);
    }
    #if defined(FAN_GUI)
    else {
      fan::graphics::gui::print_warning("Failed to load shape - extract_single_shape");
    }
    #endif
    return shape;
  }
  fan::json read_json(std::string_view path, const std::source_location& callers_path) {
    std::string json_bytes;
    fan::io::file::read(fan::io::file::find_relative_path(path, callers_path), &json_bytes);
    return fan::json::parse(json_bytes);
  }
  #endif

  void sprite_sheet_controller_t::add_state(const animation_state_t& state) {
    states.emplace_back(state);
  }

  void sprite_sheet_controller_t::add_state_front(const animation_state_t& state) {
    states.insert(states.begin(), state);
    prev_animation_id = {};
  }

  void sprite_sheet_controller_t::update(fan::graphics::shapes::shape_t& shape, const fan::vec2& velocity) {
    f32_t len = velocity.length();
    if (len > 0.01f) {
      desired_facing = velocity / len;
    }
    last_direction = velocity;

    g_shapes->visit_shape_draw_data(shape.NRI, [&](auto& props) {
      if constexpr (requires { props.sprite_sheet_data; }) {
        for (auto& state : states) {
          if (state.animation_id.id == (std::uint32_t)-1) {
            auto found = ss_lookup().find({props.sprite_sheet_data.shape_sprite_sheets, state.name});
            if (found != ss_lookup().end()) {
              state.animation_id = found->second;
            }
          }
        }
      }
    });

    for (auto& state : states) {
      if (state.trigger_type == animation_state_t::one_shot) {
        if (state.is_playing) {
          auto& sheet_data = shape.get_sprite_sheet_data();

          if (sheet_data.just_finished) {
            sheet_data.just_finished = false;

            state.is_playing = false;
            prev_animation_id = {};
            if (state.on_end) {
              state.on_end(shape);
            }
          }
          return;
        }

        if (!state.condition(shape)) continue;

        shape.set_current_sprite_sheet_id(state.animation_id);
        shape.reset_current_sprite_sheet();

        fan::graphics::all_sprite_sheets()[state.animation_id].loop = false;

        shape.play_sprite_sheet();
        shape.set_sprite_sheet_fps(state.fps);

        shape.get_sprite_sheet_data().just_finished = false;

        prev_animation_id = state.animation_id;
        state.is_playing = true;
        return;
      }

      if (!state.condition(shape)) continue;

      if (prev_animation_id != state.animation_id) {
        shape.set_current_sprite_sheet_id(state.animation_id);
        shape.reset_current_sprite_sheet();
        shape.play_sprite_sheet();
        if (!state.velocity_based_fps) {
          shape.set_sprite_sheet_fps(state.fps);
        }
        prev_animation_id = state.animation_id;
      }

      if (state.velocity_based_fps) {
        shape.set_sprite_sheet_fps(state.fps * fan::math::clamp(len / 100.f + 0.35f, 0.f, 1.f));
      }
      return;
    }
  }

  void sprite_sheet_controller_t::cancel_current() {
    for (auto& state : states) {
      state.is_playing = false;
    }
    prev_animation_id = -1;
  }

  sprite_sheet_controller_t::animation_state_t& sprite_sheet_controller_t::get_state(const std::string& name) {
    for (auto& state : states) {
      if (name == state.name) {
        return state;
      }
    }
    fan::throw_error("state not found");
    __unreachable();
  }

  void sprite_sheet_controller_t::update_image_sign(fan::graphics::shapes::shape_t& shape, const fan::vec2& direction) {
  #if defined(FAN_GUI)
    if (fan::graphics::gui::want_io()) {
      return;
    }
  #endif

    //fan::vec2 sign = shape.get_image_sign();

    //if (direction.x > 0) {
    //  if (sign.x < 0) shape.set_image_sign({1, sign.y});
    //  desired_facing.x = 1;
    //  return;
    //}
    //if (direction.x < 0) {
    //  if (sign.x > 0) shape.set_image_sign({-1, sign.y});
    //  desired_facing.x = -1;
    //  return;
    //}

    //if (desired_facing.x != 0) {
    //  int desired = (int)fan::math::sgn(desired_facing.x);
    //  if ((int)fan::math::sgn(sign.x) != desired) {
    //    shape.set_image_sign({(f32_t)desired, sign.y});
    //  }
    //}
  }

  void sprite_sheet_controller_t::enable_directional() {
    enable_directional(directional_config_t{});
  }

  void sprite_sheet_controller_t::enable_directional(const directional_config_t& config) {
    idle_threshold = config.idle_threshold;
    use_8_directions = config.use_8_directions;

    direction_map[direction_e::idle] = config.idle;
    direction_map[direction_e::up] = config.move_up;
    direction_map[direction_e::down] = config.move_down;
    direction_map[direction_e::left] = config.move_left;
    direction_map[direction_e::right] = config.move_right;

    if (use_8_directions) {
      direction_map[direction_e::up_left] = config.move_up_left;
      direction_map[direction_e::up_right] = config.move_up_right;
      direction_map[direction_e::down_left] = config.move_down_left;
      direction_map[direction_e::down_right] = config.move_down_right;
    }

    add_state({
      .name = config.idle,
      .condition = [this](fan::graphics::shapes::shape_t& s) {
        return last_direction.length() < idle_threshold;
      }
    });

    auto make_directional_condition = [this](f32_t x_min, f32_t x_max, f32_t y_min, f32_t y_max) {
      return [this, x_min, x_max, y_min, y_max](fan::graphics::shapes::shape_t& s) {
        if (last_direction.length() < idle_threshold) return false;
        fan::vec2 norm = last_direction.normalize();
        return norm.x >= x_min && norm.x <= x_max && norm.y >= y_min && norm.y <= y_max;
      };
    };

    if (use_8_directions) {
      add_state({.name = config.move_up,  
        .condition = make_directional_condition(-0.4f, 0.4f, -1.f, -0.4f)});
      add_state({.name = config.move_down, 
        .condition = make_directional_condition(-0.4f, 0.4f, 0.4f, 1.f)});
      add_state({.name = config.move_left, 
        .condition = make_directional_condition(-1.f, -0.4f, -0.4f, 0.4f)});
      add_state({.name = config.move_right, 
        .condition = make_directional_condition(0.4f, 1.f, -0.4f, 0.4f)});
      add_state({.name = config.move_up_left, 
        .condition = make_directional_condition(-1.f, -0.4f, -1.f, -0.4f)});
      add_state({.name = config.move_up_right, 
        .condition = make_directional_condition(0.4f, 1.f, -1.f, -0.4f)});
      add_state({.name = config.move_down_left, 
        .condition = make_directional_condition(-1.f, -0.4f, 0.4f, 1.f)});
      add_state({.name = config.move_down_right, 
        .condition = make_directional_condition(0.4f, 1.f, 0.4f, 1.f)});
    }
    else {
      add_state({.name = config.move_up, 
        .condition = make_directional_condition(-1.f, 1.f, -1.f, -0.4f)});
      add_state({.name = config.move_down, 
        .condition = make_directional_condition(-1.f, 1.f, 0.4f, 1.f)});
      add_state({.name = config.move_left, 
        .condition = make_directional_condition(-1.f, -0.4f, -1.f, 1.f)});
      add_state({.name = config.move_right, 
        .condition = make_directional_condition(0.4f, 1.f, -1.f, 1.f)});
    }

    auto_update_animations = true;
  }

  void sprite_sheet_controller_t::add_directional_state(const std::string& animation_name, std::uint8_t direction) {
    direction_map[direction] = animation_name;
  }

  void sprite_sheet_controller_t::set_idle_animation(const std::string& name, f32_t threshold) {
    idle_threshold = threshold;
    direction_map[direction_e::idle] = name;

    add_state({
      .name = name,
      .condition = [this](fan::graphics::shapes::shape_t& s) {
        return last_direction.length() < idle_threshold;
      }
    });
  }

  void sprite_sheet_controller_t::override_animation(std::uint8_t direction, const std::string& name) {
    direction_map[direction] = name;
    for (auto& state : states) {
      auto it = std::find_if(direction_map.begin(), direction_map.end(),
        [&](const auto& pair) { return pair.second == state.name; });
      if (it != direction_map.end() && it->first == direction) {
        state.name = name;
        break;
      }
    }
  }

  sprite_sheet_controller_t& sprite_sheet_controller_t::set_direction_animation(std::uint8_t direction, const std::string& name) {
    direction_map[direction] = name;
    return *this;
  }

  void sprite_sheet_controller_t::use_preset_2d() {
    enable_directional({});
  }

  void sprite_sheet_controller_t::load_animations(fan::graphics::shapes::shape_t& body, const std::string& base_path, const std::string& extension, const std::source_location& callers_path) {
    auto lp = fan::graphics::image_presets::pixel_art();
    for (const std::string dir : {"down", "up", "left", "right"}) {
      fan::graphics::image_t idle {base_path + "/static_" + dir + extension, lp, callers_path};
      body.add_sprite_sheet(fan::graphics::sprite_sheet_t("idle_" + dir, 1, {idle}));
      body.add_sprite_sheet(fan::graphics::sprite_sheet_t("move_" + dir, 6, {
        {base_path + "/" + dir + "_left_hand_forward" + extension, lp, callers_path}, idle,
        {base_path + "/" + dir + "_right_hand_forward" + extension, lp, callers_path}, idle
      }));
    }

    auto get_dir = [this] {
      if (std::abs(desired_facing.x) > std::abs(desired_facing.y)) return desired_facing.x > 0 ? "right" : "left";
      return desired_facing.y > 0 ? "down" : "up";
    };

    for (const std::string dir : {"down", "up", "left", "right"}) {
      add_state({.name = "idle_" + dir, .condition = [this, dir, get_dir](auto&) {
        return last_direction.length() < idle_threshold && get_dir() == dir;
      }});
    }

    auto has_speed = [this](auto&) { return last_direction.length() >= idle_threshold; };
    add_state({.name = "move_up", .velocity_based_fps = true, .condition = [this, has_speed](auto& s) { return has_speed(s) && desired_facing.y < -0.5f; }});
    add_state({.name = "move_down", .velocity_based_fps = true, .condition = [this, has_speed](auto& s) { return has_speed(s) && desired_facing.y > 0.5f; }});
    add_state({.name = "move_left", .velocity_based_fps = true, .condition = [this, has_speed](auto& s) { return has_speed(s) && desired_facing.x < -0.5f; }});
    add_state({.name = "move_right", .velocity_based_fps = true, .condition = [this, has_speed](auto& s) { return has_speed(s) && desired_facing.x > 0.5f; }});
  }
}

bool fan::graphics::shapes::culling_enabled() {
  return ((fan::graphics::culling::culling_t*)visibility)->enabled;
}

void fan::graphics::shapes::remove_shape(shape_nr_t id) {
  g_shapes->visibility_remove(id);

  shapes::shape_ids_t::nr_t gid;
  gid.gint() = id;
  auto& sd = shape_ids[gid];

  if (shape_props_freers[sd.shape_type]) {
    shape_props_freers[sd.shape_type](shape_pool_storage[sd.shape_type], sd.data_nr);
  }

  shape_ids.unlrec(gid);
}

void fan::graphics::shapes::visibility_remove(shape_nr_t id) {
  /*shapes::shape_ids_t::nr_t gid;
  gid.gint() = id;
  auto& sd = shape_ids[gid];

  if (!sd.visual) {
    return;
  }

  shaper.remove(sd.visual);

  sd.visual.sic();

  const std::uint32_t nr = id;
  if (nr < visibility.registry.visible.size()) {
    visibility.registry.visible[nr] = 0;
  }*/
  shapes::shape_ids_t::nr_t gid;
  gid.gint() = id;
  auto& sd = shape_ids[gid];

  if (!sd.visual) {
    return;
  }

  if (visibility) {
    fan::graphics::culling::remove_shape(*(fan::graphics::culling::culling_t*)visibility, sd.visual);
  }
  shaper.remove(sd.visual);
  sd.visual.sic();
}

#if defined(FAN_JSON)
  fan::graphics::shapes::shape_t::operator fan::json() {
    fan::json out;
    fan::graphics::shape_to_json(*this, &out);
    return out;
  }
  fan::graphics::shapes::shape_t::operator std::string() {
    fan::json out;
    fan::graphics::shape_to_json(*this, &out);
    return out.dump(2);
  }
  fan::graphics::shapes::shape_t::shape_t(const fan::json& json) : fan::graphics::shapes::shape_t() {
    fan::graphics::json_to_shape(json, this);
  }
  fan::graphics::shapes::shape_t::shape_t(const std::string& json_string) : fan::graphics::shapes::shape_t() {
    *this = fan::json::parse(json_string);
  }
  fan::graphics::shapes::shape_t& fan::graphics::shapes::shape_t::operator=(const fan::json& json) {
    fan::graphics::json_to_shape(json, this);
    return *this;
  }
  fan::graphics::shapes::shape_t& fan::graphics::shapes::shape_t::operator=(const std::string& json_string) {
    return fan::graphics::shapes::shape_t::operator=(fan::json::parse(json_string));
  }

  void fan::graphics::load_scaled_particles(std::vector<shape_t>& out, const fan::json& model, const fan::vec3& position, const fan::vec2& target_size) {
    if (!model.contains("shapes")) {
      return;
    }
    fan::vec2 base_size(1.f, 1.f);
    fan::vec3 sprite_pos(0.f, 0.f, 0.f);
    for (const auto& sh : model["shapes"]) {
      if (sh["shape"] == "sprite") {
        base_size = {(f32_t)sh["size"][0], (f32_t)sh["size"][1]};
        sprite_pos = {(f32_t)sh["position"][0], (f32_t)sh["position"][1], (f32_t)sh["position"][2]};
        break;
      }
    }
    fan::vec2 ratio = target_size / base_size;
    for (const auto& sh : model["shapes"]) {
      if (sh["shape"] != "particles") {
        continue;
      }
      fan::json sm = sh;
      for (auto* k : {"start_size", "end_size", "start_spread", "end_spread"}) {
        sm[k][0] = (f32_t)sm[k][0] * ratio.x;
        sm[k][1] = (f32_t)sm[k][1] * ratio.y;
      }
      sm["end_velocity"][1] = (f32_t)sm["end_velocity"][1] * ratio.y;

      shape_t p(sm);
      fan::vec3 p_pos = p.get_position();
      if (sm.contains("position")) {
        p_pos = {(f32_t)sm["position"][0], (f32_t)sm["position"][1], (f32_t)sm["position"][2]};
      }
      fan::vec3 offset = (p_pos - sprite_pos);
      offset.x *= ratio.x;
      offset.y *= ratio.y;
      p.set_position(position + offset);
      p.start_particles();
      out.push_back(std::move(p));
    }
  }

  void fan::graphics::load_emitters(std::vector<shape_t>& out, const fan::json& base_config, const fan::json& emitters, const fan::vec3& position, f32_t z_offset) {
    for (const auto& emitter : emitters) {
      fan::json sm = base_config;
      f32_t sc = emitter.contains("scale") ? (f32_t)emitter["scale"] : 1.0f;
      for (auto* k : {"start_size", "end_size", "start_spread", "end_spread"}) {
        for (int i : {0, 1}) {
          sm[k][i] = (f32_t)sm[k][i] * sc;
        }
      }
      for (auto* k : {"start_velocity", "end_velocity"}) {
        sm[k][1] = (f32_t)sm[k][1] * sc;
      }
      sm["count"] = std::max<std::uint32_t>(10, (std::uint32_t)((f32_t)sm["count"] * sc));

      shape_t p(sm);
      fan::vec2 offset(0, 0);
      if (emitter.contains("offset")) {
        offset = {(f32_t)emitter["offset"][0], (f32_t)emitter["offset"][1]};
      }
      p.set_position(position + fan::vec3(offset.x, offset.y, z_offset));
      p.start_particles();
      out.push_back(std::move(p));
    }
  }
#endif
#endif
#endif

#endif

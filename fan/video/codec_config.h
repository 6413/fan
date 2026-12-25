// What the encoders and decoders share on every platform: included inside fan::graphics by codec.ixx and by the
// browser's (fan/web/engine/codec.ixx)
struct codec_config_t {
  enum codec_type_e {
    H264 = 0,
    H265,
    AV1
  };

  enum rate_control_e {
    CBR = 0,
    VBR,
    CRF
  };

  enum scaling_quality_e {
    SCALING_FASTEST = 0,
    SCALING_FAST,
    SCALING_BALANCED,
    SCALING_HIGH,
    SCALING_HIGHEST
  };

  scaling_quality_e scaling_quality = SCALING_HIGHEST;

  codec_type_e codec = H264;
  rate_control_e rate_control = CBR;
  // colour at full resolution (4:4:4) instead of a quarter: sharp coloured text. NVENC with H.264 or HEVC only
  // (no AV1 encoder or decoder has it); the viewer's card has to decode 4:4:4
  bool chroma_444 = false;

  int bitrate = 2000000;
  int crf_value = 23;

  int frame_rate = 30;

  int width = 1280;
  int height = 720;
  int gop_size = 30;

  bool use_hardware = true;
  // only encoders that run on the CPU (x264 and the like): the graphics card's encoders are skipped
  bool software_only = false;

};

struct codec_update_e {
  enum {
    codec = 1 << 0,
    rate_control = 1 << 1,
    frame_rate = 1 << 2,
    force_keyframe = 1 << 3,
    scaling_quality = 1 << 4
  };

};

const char* get_scaling_quality_name(codec_config_t::scaling_quality_e quality) {
  switch (quality) {
  case codec_config_t::SCALING_FASTEST: return "Fastest (Point)";

  case codec_config_t::SCALING_FAST: return "Fast (Bilinear)";
  case codec_config_t::SCALING_BALANCED: return "Balanced (Bilinear+)";
  case codec_config_t::SCALING_HIGH: return "High (Bicubic)";
  case codec_config_t::SCALING_HIGHEST: return "Highest (Lanczos)";

  default: return "Unknown";
  }
}

struct resolution_system_t {
  struct resolution_t {
    std::uint32_t width, height;

    std::string name;
    std::string category;
    f32_t aspect_ratio() const { return static_cast<f32_t>(width) / height; }
  };

  static const std::vector<resolution_t>& get_all_resolutions() {
    static const std::vector<resolution_t> resolutions = {
      {3840, 2160, "3840x2160", "4K UHD"}, {2560, 1440, "2560x1440", "QHD/1440p"}, {1920, 1080, "1920x1080", "Full HD/1080p"},
      {1600, 900,  "1600x900",  "HD+"}, {1366, 768,  "1366x768",  "WXGA"}, {1280, 720,  "1280x720",  "HD/720p"},
      {854,  480,  "854x480",   "FWVGA"}, {2560, 1600, "2560x1600", "WQXGA"}, {1920, 1200, "1920x1200", "WUXGA"},

      {1680, 1050, "1680x1050", "WSXGA+"}, {1440, 900,  "1440x900",  "WXGA+"}, {1280, 800,  "1280x800",  "WXGA"},
      {1600, 1200, "1600x1200", "UXGA"}, {1400, 1050, "1400x1050", "SXGA+"}, {1280, 1024, "1280x1024", "SXGA"},
      {1024, 768,  "1024x768",  "XGA"}, {800,  600,  "800x600",   "SVGA"}, {640,  480,  "640x480",   "VGA"},
      {3440, 1440, "3440x1440", "UWQHD"}, {2560, 1080, "2560x1080", "UW-FHD"}, {1920, 800,  "1920x800",  "UW-WXGA"},

      {2048, 1152, "2048x1152", "QWXGA"}, {1856, 1392, "1856x1392", "Custom"}, {1600, 1024, "1600x1024", "Custom 25:16"},
      {1536, 864,  "1536x864",  "Custom 16:9"}, {1344, 756,  "1344x756",  "Custom 16:9"},
    };

    return resolutions;
  }

  static std::map<std::string, std::vector<resolution_t>> get_resolutions_by_category() {
    std::map<std::string, std::vector<resolution_t>> categorized;

    for (const auto& res : get_all_resolutions()) categorized[res.category].push_back(res);
    return categorized;
  }

  static std::vector<resolution_t> get_resolutions_by_aspect(f32_t target_aspect, f32_t tolerance = 0.01f) {
    std::vector<resolution_t> filtered;

    for (const auto& res : get_all_resolutions()) {
      if (std::abs(res.aspect_ratio() - target_aspect) <= tolerance) filtered.push_back(res);

    }
    std::sort(filtered.begin(), filtered.end(),
      [](const resolution_t& a, const resolution_t& b) { return (a.width * a.height) > (b.width * b.height); });

    return filtered;
  }

  static std::vector<std::string> get_display_strings(bool include_category = false) {
    std::vector<std::string> display_strings;

    if (include_category) {
      for (const auto& [category, resolutions] : get_resolutions_by_category()) {
        for (const auto& res : resolutions) display_strings.push_back(res.name + " (" + category + ")");

      }
    }
    else {
      for (const auto& res : get_all_resolutions()) display_strings.push_back(res.name);

    }
    return display_strings;

  }

  static std::vector<resolution_t> get_popular_resolutions() {
    return {
      {3840, 2160, "3840x2160", "4K UHD"}, {2560, 1440, "2560x1440", "QHD"}, {1920, 1080, "1920x1080", "Full HD"},
      {1680, 1050, "1680x1050", "WSXGA+"}, {1600, 900,  "1600x900",  "HD+"}, {1440, 900,  "1440x900",  "WXGA+"},
      {1366, 768,  "1366x768",  "WXGA"}, {1280, 720,  "1280x720",  "HD"}, {1024, 768,  "1024x768",  "XGA"},

       {800,  600,  "800x600",   "SVGA"}
    };

  }

  static resolution_t get_optimal_resolution(std::uint32_t screen_width, std::uint32_t screen_height) {
    f32_t screen_aspect = static_cast<f32_t>(screen_width) / screen_height;

    auto matching_aspect = get_resolutions_by_aspect(screen_aspect, 0.02f);
    if (!matching_aspect.empty()) {
      for (const auto& res : matching_aspect) {
        if (res.width <= screen_width && res.height <= screen_height) return res;

      }
      return matching_aspect.back();

    }
    return {1920, 1080, "1920x1080", "Full HD"};

  }
};

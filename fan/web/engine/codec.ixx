// fan.graphics.video.codec for the browser: its own encoders and decoders (WebCodecs) under the names the rest of
// fan and its programs use. The work is in fan.graphics.video.screen, a page has no codec library to call
export module fan.graphics.video.codec;

import std;
import fan.types;
import fan.types.vector;
import fan.graphics.common_context;

export namespace fan {
  namespace graphics {
    #include <fan/video/codec_config.h>

    struct libav_encoder_t {
      bool open(const codec_config_t&, const fan::vec2& = {0, 0}) {
        initialized_ = true;
        return true;
      }
      void close() {}
      bool is_initialized() const { return initialized_; }
      bool uses_gpu_frames() const { return true; }
      bool uses_intra_refresh() const { return false; }
      // browsers don't tell how hard a frame was squeezed
      f32_t compression() const { return -1.f; }
      std::string get_codec_name() const {
        std::lock_guard<std::mutex> guard(name_mutex_);
        return codec_name_;
      }
      // both are taken over with the next frame
      bool set_output_scale(f32_t scale) {
        output_scale_ = scale;
        return true;
      }
      int active_bitrate() const { return active_bitrate_.load(std::memory_order_relaxed); }
      bool set_active_bitrate(int bitrate) {
        active_bitrate_ = bitrate;
        return true;
      }
      static std::vector<std::string> get_available_encoders() { return {"h264", "hevc", "av1"}; }

      std::atomic<bool> initialized_ {false};
      std::atomic<int> active_bitrate_ {0};
      std::atomic<f32_t> output_scale_ {1.f};
      mutable std::mutex name_mutex_;
      std::string codec_name_;
    };

    // the browser's pictures have the engine's own format already
    inline std::uint8_t convert_pixel_format(std::uint8_t format) { return format; }

    struct libav_decoder_t {
      struct decode_result_t {
        bool success = false;
        fan::vec2ui image_size;
        std::uint8_t pixel_format = 0;
        std::array<std::vector<std::uint8_t>, 4> plane_data;
        std::array<fan::vec2ui, 4> stride;
        std::vector<int> linesize;
        std::int64_t pts = 0;
      };
      static std::vector<std::string> get_available_hw_decoders() { return {}; }
      bool open() { return false; }
      void close() {}
      // the browser picks, on the graphics card where it can
      bool has_hardware_support() const { return true; }
      std::string get_hardware_type_string() const { return "the browser"; }
      void flush() {}
      std::vector<decode_result_t> decode_packet(const std::uint8_t*, std::size_t, const std::string&, bool = true,
        fan::vec2ui = {0, 0}, codec_config_t::scaling_quality_e = codec_config_t::SCALING_FAST) { return {}; }

      bool initialized_ = true;
      std::string codec_name_ = "browser";
      bool using_hardware_ = true;
      bool allow_hardware_ = true;
      bool codec_switched_ = false;
      bool cpu_only = false;
      std::string resize_to;
    };
  }

  // reading a video file: not here yet, open says no
  struct mp4_demuxer_t {
    bool open(const char*) { return false; }
    void close() {}
    f32_t get_fps() const { return 30.f; }
    f32_t get_duration() const { return 0.f; }
    f64_t get_time_base() const { return 0.0; }
    fan::vec2ui get_video_size() const { return 0; }
    bool seek(f32_t) { return false; }
    bool read_raw_packet(std::vector<std::uint8_t>&, std::int64_t&) { return false; }
    bool read_annexb_packet(std::vector<std::uint8_t>&, std::int64_t&) { return false; }
    bool needs_annexb() const { return false; }
    std::string get_codec_name() const { return {}; }
  };
}

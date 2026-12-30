module;

#include <cstdint>

// fan.graphics.video.screen for the browser: the same encoder and decoder structs a program uses on the desktop.
// Capture is the browser's share dialog (or a camera), encoding and decoding WebCodecs. Those live on the page's
// thread, the functions here are called from the program's own encode and decode threads and wait like they do there
export module fan.graphics.video.screen;

export import fan.graphics.video.codec;

import std;
import fan.types;
import fan.types.vector;
import fan.graphics.common_context;
import fan.graphics.shapes;
import fan.web.video;

export namespace fan {
  namespace graphics {
    struct screen_encode_t;

    struct screen_capture_t {
      struct {
        fan::vec2ui Resolution = 0;
        std::uint32_t LineSize = 0;
      } Geometry;
      // as on Windows: whether an HDR screen is shared, and how bright it comes out
      std::atomic<bool> hdr_active {false};
      std::atomic<f32_t> hdr_exposure {1.f};
    };

    struct camera_device_t {
      std::string id;
      std::string name;
    };
    std::vector<camera_device_t> get_camera_devices();

    struct resolution_manager_t {
      struct detected_info_t {
        std::uint32_t screen_width = 0, screen_height = 0;
        f32_t screen_aspect = 16.f / 9.f;
        resolution_system_t::resolution_t optimal_resolution;
        std::vector<resolution_system_t::resolution_t> matching_aspect_resolutions;
      };
      detected_info_t detected_info;
      bool auto_detected = false;

      void detect_and_set_optimal(screen_encode_t& encoder);
      std::vector<std::pair<std::string, f32_t>> get_aspect_ratio_options() {
        return {
          {"16:9", 16.0f / 9.0f},
          {"16:10", 16.0f / 10.0f},
          {"4:3", 4.0f / 3.0f},
          {"21:9", 21.0f / 9.0f},
          {"Auto (Screen Native)", detected_info.screen_aspect}
        };
      }
    };

    struct screen_encode_t {
      screen_encode_t();
      ~screen_encode_t();

      bool open();
      bool update_scaling_quality(codec_config_t::scaling_quality_e quality) {
        config_.scaling_quality = quality;
        return true;
      }
      bool is_initialized() const { return encoder_.is_initialized(); }
      static std::vector<std::string> get_encoders() { return libav_encoder_t::get_available_encoders(); }

      struct encode_data_t {
        std::vector<std::uint8_t> data;
        bool is_keyframe = false;
        std::int64_t timestamp = 0;
      };

      // waits for the next picture. The first call opens the browser's share dialog
      bool screen_read();
      // hands that picture to the encoder and waits a moment for what comes out
      bool encode_write();
      std::size_t encode_read(std::uint8_t** data);
      void sleep_thread() {}

      void set_camera(bool enabled, const std::string& device_id);
      bool is_camera() const { return camera_active_; }
      void poll_source();
      void close_screen();
      void set_user_resolution(std::uint32_t width, std::uint32_t height);

      bool capture_ready() const { return capturing_.load(std::memory_order_relaxed); }
      // the browser tells of an ended share itself (capture_open_failed)
      bool capture_lost() const { return false; }
      bool take_capture_open_failed() { return capture_open_failed.exchange(false); }
      void cancel_capture_open();
      // the browser asks each time, it gives nothing to skip that with
      std::string restore_token() { return {}; }
      void set_resume_token(const std::string&) {}

      codec_config_t config_;
      std::string name = "browser";
      std::uintptr_t new_codec = 0;
      std::atomic<std::uint8_t> update_flags = 0;
      std::atomic<std::uint8_t> encode_write_flags = 0;
      bool user_set_resolution = false;
      std::uint32_t user_width = 0, user_height = 0;
      resolution_manager_t resolution_manager;
      libav_encoder_t encoder_;
      screen_capture_t mdscr;
      std::uint8_t* screen_buffer = nullptr; // the picture stays with the browser
      std::uint64_t capture_time_ns = 0;
      std::uint64_t new_frames = 0;
      std::uint64_t screen_wait_ns = 0;
      // the browser gives the frames, at its own times
      struct capture_thread_t {
        std::uint64_t refresh_interval_ns() const { return 0; }
      } capture_thread_;
      std::atomic<std::uint64_t> picker_thrown = 0, picker_late = 0, picker_step_ns = 0, picker_tolerance_ns = 0;
      encode_data_t current_packet_;
      std::mutex data_mutex;
      std::mutex mutex;
      std::atomic<bool> capture_open_failed {false};

      std::atomic<bool> capturing_ {false};
      std::atomic<bool> camera_active_ {false};
      std::mutex source_mutex_;
      bool want_camera_ = false;
      std::string wanted_camera_id_;
      std::string camera_id_;
      std::atomic<bool> source_changed_ = false;
      struct state_t;
      std::shared_ptr<state_t> state;
    };

    struct screen_decode_t {
      screen_decode_t();
      ~screen_decode_t();

      bool open();
      void close();
      bool is_initialized() const { return open_; }
      void graphics_queue_callback(const std::function<void()>& f) {
        std::lock_guard<std::mutex> lock(mutex);
        graphics_queue.emplace_back(f);
      }
      static std::vector<std::string> get_decoders() { return {"auto-detect"}; }

      struct decode_data_t {
        std::array<std::vector<std::uint8_t>, 4> data;
        std::array<fan::vec2ui, 4> stride;
        fan::vec2ui image_size = {0, 0};
        std::uint8_t pixel_format = 0;
        std::uint8_t type = 0;
        int gpu_slot = -1;
        std::uint64_t gpu_frame_id = 0;
        int brightest = -1; // not measured here
      };
      bool zero_copy_active() const { return true; }
      // More packets wait behind the one given next: decode doesn't wait for its picture then, up to two are on their way.
      // One at a time a decoder that takes a little longer than a frame for each never caught up, the packets piled up.
      // Four were no faster in a test and fewer pictures were shown
      std::atomic<bool> more_waiting {false};
      decode_data_t decode(void* data, std::uintptr_t length, fan::graphics::shape_t& universal_image_renderer);
      // on the thread that draws
      bool show_gpu_frame(const decode_data_t& frame, fan::graphics::shape_t& universal_image_renderer);
      void recycle(decode_data_t&) {}
      // what the browser's decoder is doing, names and values
      std::vector<std::pair<std::string, std::string>> debug_values();

      std::string name = "auto-detect";
      std::uintptr_t new_codec = 0;
      std::atomic<std::uint8_t> update_flags = 0;
      fan::vec2ui decoded_size;
      libav_decoder_t decoder_;
      std::mutex mutex;
      std::vector<std::function<void()>> graphics_queue;
      std::function<void()> reload_codec_cb = [] {};

      std::atomic<bool> open_ {false};
      struct state_t;
      std::shared_ptr<state_t> state;
    };
  }
}

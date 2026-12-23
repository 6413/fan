module;

#if defined (FAN_WINDOW) && defined(FAN_VIDEO)

#if defined(FAN_2D)
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/log.h>
#include <libswscale/swscale.h>
}
#if defined(_WIN32)
struct ID3D11Device;
struct ID3D11Texture2D;
#endif
#endif

#endif

export module fan.graphics.video.codec;

#if defined (FAN_WINDOW) && defined(FAN_VIDEO)

import std;

#if defined(FAN_2D)
import fan.print.error;
import fan.types;
import fan.types.vector;
import fan.graphics.common_context;
import fan.graphics;
import fan.time;
import fan.print;
import fan.event;

export namespace fan {
  namespace graphics {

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
    int get_sws_flags(codec_config_t::scaling_quality_e quality) {
      switch (quality) {
      case codec_config_t::SCALING_FASTEST: return SWS_POINT;
      case codec_config_t::SCALING_FAST: return SWS_FAST_BILINEAR;
      case codec_config_t::SCALING_BALANCED: return SWS_BILINEAR;
      case codec_config_t::SCALING_HIGH: return SWS_BICUBIC;
      case codec_config_t::SCALING_HIGHEST: return SWS_LANCZOS;
      default: return SWS_FAST_BILINEAR;
      }
    }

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

    std::uint8_t convert_pixel_format(::AVPixelFormat fmt) {
      switch (fmt) {
      case AV_PIX_FMT_YUV420P: return fan::graphics::image_format_e::yuv420p;
      case AV_PIX_FMT_YUV444P: return fan::graphics::image_format_e::yuv444p;

      case AV_PIX_FMT_NV12: return fan::graphics::image_format_e::nv12;
      case AV_PIX_FMT_BGRA: return fan::graphics::image_format_e::bgra;
      default: return 0;

      }
    }

    // a device type that failed once (no cuda gpu, no driver) is not retried, each attempt is slow and logs errors
    inline bool create_hw_device(AVBufferRef** out, AVHWDeviceType type) {
      static std::mutex mutex;
      static std::unordered_set<int> unavailable;
      {
        std::lock_guard lock(mutex);
        if (unavailable.contains((int)type)) return false;
      }
      if (av_hwdevice_ctx_create(out, type, nullptr, nullptr, 0) == 0) return true;
      std::lock_guard lock(mutex);
      unavailable.insert((int)type);
      return false;
    }

    // the decoders share one device (one CUDA context) per type: each one made its own, and a CUDA context alone takes
    // a lot of graphics memory. With the watched stream and the corner preview both on an NVIDIA card that ran the
    // card out of memory on Linux (the watched picture lost its colour plane). NVIDIA recommends sharing it. Kept for
    // the whole run
    inline bool shared_decoder_device(AVBufferRef** out, AVHWDeviceType type) {
      static std::mutex mutex;
      static std::unordered_map<int, AVBufferRef*> devices;
      std::lock_guard lock(mutex);
      auto found = devices.find((int)type);
      if (found == devices.end()) {
        AVBufferRef* device = nullptr;
        if (!create_hw_device(&device, type)) {
          return false;
        }
        found = devices.emplace((int)type, device).first;
      }
      *out = av_buffer_ref(found->second);
      return *out != nullptr;
    }

    struct libav_encoder_t {
      struct gpu_state_t;

      struct encoder_state_t {
        const AVCodec* codec = nullptr;

        AVCodecContext* codec_ctx = nullptr;
        AVFrame* frame = nullptr;
        AVPacket* packet = nullptr;
        SwsContext* sws_ctx = nullptr;

        std::uint8_t* converted_data[4] = {nullptr};
        int converted_linesize[4] = {0};
        std::string codec_name;
        bool initialized = false;

        AVBufferRef* hw_device_ctx = nullptr;
        // set for vaapi: frames are converted on the cpu into `frame` and uploaded into this pool
        AVBufferRef* hw_frames_ctx = nullptr;
        AVHWDeviceType hw_type = AV_HWDEVICE_TYPE_NONE;
        fan::vec2 screencap_res;
        codec_config_t config;
        // the settings it was asked to open with (config above has the size made even): a reopen asked for with
        // the same ones changes nothing and is skipped
        codec_config_t requested;
        gpu_state_t* gpu = nullptr;
        // the picture is refreshed a column at a time over the gop instead of in one big keyframe
        bool intra_refresh = false;
      };

      std::atomic<encoder_state_t*> active_encoder_ {nullptr};

      std::atomic<encoder_state_t*> pending_cleanup_ {nullptr};
      encoder_state_t encoder_a_, encoder_b_;

      codec_config_t config_;
      std::string codec_name_;
      bool initialized_ = false;
      fan::vec2 screencap_res_;

      std::atomic<bool> needs_codec_reinit_ {false};
      codec_config_t pending_config_;

    #if defined(_WIN32)
      // set to the capture's device to encode its textures directly, null means the cpu path
      ID3D11Device* gpu_device_ = nullptr;

      bool open_gpu_state(encoder_state_t* encoder, const codec_config_t& config);
      static bool convert_texture(encoder_state_t* encoder, ID3D11Texture2D* texture, AVFrame* frame);
      void fall_back_to_cpu();
    #endif
      static void destroy_gpu_state(encoder_state_t* encoder);

      bool uses_gpu_frames() {
      #if defined(_WIN32)
        encoder_state_t* encoder = active_encoder_.load();
        return gpu_device_ && encoder && encoder->gpu;
      #else
        return false;
      #endif
      }

      inline static thread_local std::chrono::steady_clock::time_point last_cleanup_time_ = std::chrono::steady_clock::now();

      static std::unordered_map<codec_config_t::codec_type_e, std::vector<std::string>> get_codec_names() {
        return {
          {codec_config_t::H264, {"h264_nvenc", "h264_amf", "h264_vaapi", "libx264"}},
          {codec_config_t::H265, {"hevc_nvenc", "hevc_amf", "hevc_vaapi", "libx265"}},
          {codec_config_t::AV1, {"av1_nvenc", "av1_amf", "av1_vaapi", "libaom-av1", "libsvtav1"}}
        };

      }

      // keyframes are the most expensive frames to send, viewers ask for one when they need it
      static int gop_size_for(const codec_config_t& config) {
        return std::max(config.gop_size, config.frame_rate * 2);
      }

      static SwsContext* create_sws_context(encoder_state_t* encoder, const codec_config_t& config, codec_config_t::scaling_quality_e quality);
      static bool convert_frame(encoder_state_t* encoder, std::uint8_t* bgra_data, int stride);

      bool update_scaling_quality(codec_config_t::scaling_quality_e new_quality) {
        encoder_state_t* encoder = active_encoder_.load();

        // the video processor has one quality
        if (encoder && encoder->gpu) return true;

        if (!encoder || !encoder->sws_ctx) return false;

        sws_freeContext(encoder->sws_ctx);
        encoder->sws_ctx = nullptr;

        encoder->sws_ctx = create_sws_context(encoder, encoder->config, new_quality);

        if (!encoder->sws_ctx) return false;

        encoder->config.scaling_quality = new_quality;
        config_.scaling_quality = new_quality;
        return true;

      }

      bool init_hardware_acceleration(encoder_state_t* encoder, const codec_config_t& config) {
        if (!config.use_hardware) return false;

        std::vector<AVHWDeviceType> hw_types = {
          AV_HWDEVICE_TYPE_CUDA, AV_HWDEVICE_TYPE_D3D11VA, AV_HWDEVICE_TYPE_DXVA2,
          AV_HWDEVICE_TYPE_VAAPI, AV_HWDEVICE_TYPE_VIDEOTOOLBOX
        };

        for (auto type : hw_types) {
          if (create_hw_device(&encoder->hw_device_ctx, type)) {
            encoder->hw_type = type;

            return true;
          }
        }
        return false;

      }

      AVPixelFormat choose_encoder_pixel_format(const std::string& encoder_name) {
        if (encoder_name.find("nvenc") != std::string::npos ||
          encoder_name.find("amf") != std::string::npos ||
          encoder_name.find("qsv") != std::string::npos ||
          encoder_name.find("vaapi") != std::string::npos ||
          encoder_name.find("videotoolbox") != std::string::npos) {
          return AV_PIX_FMT_NV12;

        }
        return AV_PIX_FMT_YUV420P;

      }

      bool find_and_init_codec(encoder_state_t* encoder, const codec_config_t& config);
      bool open_codec(encoder_state_t* encoder, const codec_config_t& config, const std::string& name, bool use_gpu, bool low_power = false, bool intra_refresh = true, bool basic = false);
      static bool open_vaapi_frames(encoder_state_t* encoder, const codec_config_t& config);
      // the format the cpu writes into, the codec's own format is a gpu surface for vaapi
      static AVPixelFormat cpu_pixel_format(const encoder_state_t* encoder) {
        return encoder->hw_frames_ctx ? AV_PIX_FMT_NV12 : encoder->codec_ctx->pix_fmt;
      }
      void apply_pending_reinit();

      void cleanup_encoder_state(encoder_state_t* encoder) {
        destroy_gpu_state(encoder);
        if (encoder->sws_ctx) {
          sws_freeContext(encoder->sws_ctx);

          encoder->sws_ctx = nullptr;
        }
        if (encoder->converted_data[0]) av_freep(&encoder->converted_data[0]);
        if (encoder->frame) av_frame_free(&encoder->frame);
        if (encoder->packet) av_packet_free(&encoder->packet);

        if (encoder->codec_ctx) avcodec_free_context(&encoder->codec_ctx);
        if (encoder->hw_frames_ctx) av_buffer_unref(&encoder->hw_frames_ctx);
        if (encoder->hw_device_ctx) av_buffer_unref(&encoder->hw_device_ctx);

        encoder->initialized = false;
        encoder->codec = nullptr;
        encoder->codec_name.clear();
        encoder->hw_type = AV_HWDEVICE_TYPE_NONE;

      }

      bool init_encoder_state(encoder_state_t* encoder, const codec_config_t& config, const fan::vec2& screencap_res);

      void maybe_cleanup_old_encoder() {
        auto now = std::chrono::steady_clock::now();

        if (now - last_cleanup_time_ < std::chrono::milliseconds(100)) return;
        last_cleanup_time_ = now;

        encoder_state_t* old = pending_cleanup_.exchange(nullptr);
        if (old) cleanup_encoder_state(old);

      }

    public:
      libav_encoder_t() {
        active_encoder_.store(&encoder_a_);

      }
      ~libav_encoder_t() { close(); }

      bool open(const codec_config_t& config, const fan::vec2& screencap_res = {0, 0}) {
        config_ = config;

        screencap_res_ = screencap_res;
        encoder_state_t* encoder = active_encoder_.load();
        if (init_encoder_state(encoder, config, screencap_res)) {
          initialized_ = true;

          codec_name_ = encoder->codec_name;
          // opened with the newest settings: a reopen asked for before (a codec choice made while not sharing)
          // would open it a second time right after, the first frames of a share started twice
          needs_codec_reinit_.store(false);
          return true;
        }
        static constexpr const char* codec_names[] = {"H264", "H265", "AV1"};
        fan::print_impl(std::string("failed to open ") + codec_names[config.codec] + " encoder: " +
          std::to_string(config.width) + "x" + std::to_string(config.height) + " from " +
          std::to_string((int)encoder->screencap_res.x) + "x" + std::to_string((int)encoder->screencap_res.y) +
          (config.use_hardware ? ", hardware" : ", software"));
        return false;

      }

      void close() {
        cleanup_encoder_state(&encoder_a_);
        cleanup_encoder_state(&encoder_b_);

        initialized_ = false;
      }

      struct encode_result_t {
        std::vector<std::uint8_t> data;

        bool is_keyframe = false;
        std::int64_t pts = 0;
        std::int64_t dts = 0;

        encode_result_t() = default;
        encode_result_t(const encode_result_t&) = delete;

        encode_result_t& operator=(const encode_result_t&) = delete;
        encode_result_t(encode_result_t&&) = default;
        encode_result_t& operator=(encode_result_t&&) = default;
      };

      std::vector<encode_result_t> encode_frame(std::uint8_t* bgra_data, int stride, std::int64_t pts, bool force_keyframe = false);
      bool submit_frame(encoder_state_t* encoder, AVFrame* frame, std::int64_t pts, bool force_keyframe, std::vector<encode_result_t>& results);
    #if defined(_WIN32)
      std::vector<encode_result_t> encode_texture(ID3D11Texture2D* texture, std::int64_t pts, bool force_keyframe);
      // the view of the capture texture is made again with the next frame (the capture made a new texture)
      void forget_input_texture();
    #endif

      bool update_config(const codec_config_t& new_config, std::uint8_t update_flags);

      const std::string& get_codec_name() const {
        return codec_name_;

      }
      // the bitrate the encoder runs at now, and a change of it for a while (the network can't take more), from the
      // encoding thread. The configured one (config_) stays: the next update_config goes back to it
      // the part of the chosen size the encoder makes, 1 for all of it. Lower while the graphics card's memory is
      // full: a smaller picture takes less of it and less work. A change opens the encoder again (a keyframe)
      bool set_output_scale(float scale) {
        scale = std::clamp(scale, 0.25f, 1.f);
        if (std::abs(scale - output_scale_.load(std::memory_order_relaxed)) < 0.01f) {
          return false;
        }
        output_scale_.store(scale, std::memory_order_relaxed);
        if (initialized_ && !needs_codec_reinit_.load()) {
          pending_config_ = config_;
          needs_codec_reinit_.store(true);
        }
        return true;
      }
      float output_scale() const { return output_scale_.load(std::memory_order_relaxed); }
      std::atomic<float> output_scale_{1.f};

      int active_bitrate() const {
        encoder_state_t* encoder = active_encoder_.load();
        return encoder ? encoder->config.bitrate : 0;
      }
      bool set_active_bitrate(int bitrate);
      // how hard the last frame was squeezed to fit the bitrate, as the encoder tells it: 0 nothing lost, about 20
      // clean, over 30 detail is visibly gone, 51 the most. The scale of H.264 and HEVC (QP), AV1's own is turned
      // into it. -1 when the encoder doesn't tell
      float compression() const { return compression_.load(std::memory_order_relaxed); }
      std::atomic<float> compression_{-1.f};
      // the encoder renews the picture with intra refresh, it makes keyframes only when asked for one
      bool uses_intra_refresh() const {
        encoder_state_t* encoder = active_encoder_.load();
        return encoder && encoder->intra_refresh;
      }
      bool is_initialized() const {
        return initialized_;

      }

      static std::vector<std::string> get_available_encoders() {
        std::vector<std::string> encoders;

        auto codec_names = get_codec_names();

        for (const auto& [type, names] : codec_names) {
          for (const auto& name : names) {
            if (avcodec_find_encoder_by_name(name.c_str())) {
              encoders.push_back(name);

            }
          }
        }
        return encoders;

      }
    };


    struct libav_decoder_t {
      const AVCodec* codec_ = nullptr;
      AVCodecContext* codec_ctx_ = nullptr;

      AVFrame* frame_ = nullptr;
      AVFrame* hw_frame_ = nullptr;
      AVPacket* packet_ = nullptr;
      SwsContext* sws_ctx_ = nullptr;

      bool initialized_ = false;

      std::string codec_name_;
      bool using_hardware_ = false;
      // false: the CPU decoder is used even when the graphics card could decode. Read when the codec opens
      bool allow_hardware_ = true;
      std::uint32_t decode_failures_ = 0;
      // the codec of the open decoder ("h264", "hevc", "av1"), and the one the graphics card failed on: that one
      // opens on the CPU next time (when there is a CPU decoder for it), not on the card again. Kept across close()
      std::string current_codec_;
      std::string hw_failed_codec_;
      // set when the stream's codec changed and the decoder was opened again: the caller asks for a keyframe, what
      // came before one in the new codec can't be decoded
      bool codec_switched_ = false;
      // plane buffers given back by the caller, reused so frames don't reallocate
      std::vector<std::vector<std::uint8_t>> spare_planes_;
      // the stream's frames come in several slices, set from the first packet
      bool sliced_stream_ = false;
      enum AVPixelFormat hw_pixel_format_ = AV_PIX_FMT_NONE;

      AVBufferRef* hw_device_ctx_ = nullptr;
      AVHWDeviceType hw_type_ = AV_HWDEVICE_TYPE_NONE;
      // decodes on the CPU only: a second picture (the corner preview) doesn't take another hardware decoder and its
      // graphics memory from the main one
      bool cpu_only = false;
      // "WxH": an NVIDIA decoder gives its pictures this size, scaled on the card (the corner preview: a quarter of
      // the memory for its output and zero copy buffers). Empty: the stream's own size. Read when the decoder opens
      std::string resize_to;

      static std::unordered_map<std::string, std::vector<std::string>> get_hw_decoder_names() {
        return {
          {"h264", {"h264_cuvid", "h264_qsv", "h264_videotoolbox", "h264_vaapi", "h264_dxva2", "h264_d3d11va"}},
          {"hevc", {"hevc_cuvid", "hevc_qsv", "hevc_videotoolbox", "hevc_vaapi", "hevc_dxva2", "hevc_d3d11va"}},
          {"av1", {"av1_cuvid", "av1_qsv", "av1_videotoolbox", "av1_vaapi"}},
          {"vp9", {"vp9_cuvid", "vp9_qsv", "vp9_vaapi"}}
        };

      }

      static enum AVPixelFormat get_hw_pixel_format(AVHWDeviceType type) {
        switch (type) {
        case AV_HWDEVICE_TYPE_CUDA: return AV_PIX_FMT_CUDA;

        case AV_HWDEVICE_TYPE_QSV: return AV_PIX_FMT_QSV;
        case AV_HWDEVICE_TYPE_VAAPI: return AV_PIX_FMT_VAAPI;
        case AV_HWDEVICE_TYPE_DXVA2: return AV_PIX_FMT_DXVA2_VLD;
        case AV_HWDEVICE_TYPE_D3D11VA: return AV_PIX_FMT_D3D11;
        case AV_HWDEVICE_TYPE_VIDEOTOOLBOX: return AV_PIX_FMT_VIDEOTOOLBOX;

        default: return AV_PIX_FMT_NONE;
        }
      }

      static enum AVPixelFormat get_hw_format(AVCodecContext* ctx, const enum AVPixelFormat* pix_fmts) {
        libav_decoder_t* decoder = static_cast<libav_decoder_t*>(ctx->opaque);

        for (const enum AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; p++) {
          if (*p == decoder->hw_pixel_format_) return *p;

        }
        return AV_PIX_FMT_NONE;

      }

      bool init_hardware_acceleration() {
        std::vector<std::pair<AVHWDeviceType, const char*>> hw_types = {
          // D3D11VA before DXVA2: the newer one, and the one AV1 on AMD and Intel cards decodes best with
          {AV_HWDEVICE_TYPE_CUDA, "cuda"}, {AV_HWDEVICE_TYPE_QSV, "qsv"}, {AV_HWDEVICE_TYPE_VAAPI, "vaapi"},
          {AV_HWDEVICE_TYPE_D3D11VA, "d3d11va"}, {AV_HWDEVICE_TYPE_DXVA2, "dxva2"}, {AV_HWDEVICE_TYPE_VIDEOTOOLBOX, "videotoolbox"}
        };

        for (const auto& [type, name] : hw_types) {
          if (shared_decoder_device(&hw_device_ctx_, type)) {
            hw_type_ = type;

            hw_pixel_format_ = get_hw_pixel_format(type);
            return true;
          }
        }
        return false;

      }

      bool find_and_init_hw_decoder(const std::string& codec_type);

      static void ffmpeg_log_callback(void* ptr, int level, const char* fmt, va_list vl) {
        if (level > AV_LOG_WARNING) return;

        char buffer[2048];
        vsnprintf(buffer, sizeof(buffer), fmt, vl);
        std::size_t len = strlen(buffer);

        if (len && buffer[len - 1] == '\n') buffer[len - 1] = '\0';
        fan::write_error_to_disk(buffer);

      }

      void init_ffmpeg_logging() {
        av_log_set_callback(ffmpeg_log_callback);
        av_log_set_level(AV_LOG_VERBOSE);

      }

      bool find_and_init_sw_decoder(const std::string& codec_type) {
        // first one this FFmpeg has. AV1: FFmpeg's own "av1" decodes only with a graphics card attached, on the CPU it
        // gives no picture at all (it failed every frame and was opened again every 5); dav1d or libaom decode on the CPU
        std::unordered_map<std::string, std::vector<std::string>> sw_decoders = {
          {"h264", {"h264"}}, {"hevc", {"hevc"}}, {"av1", {"libdav1d", "libaom-av1", "av1"}}, {"vp9", {"vp9"}}
        };

        auto found = sw_decoders.find(codec_type);
        if (found == sw_decoders.end()) return false;

        init_ffmpeg_logging();
        codec_ = nullptr;
        std::string chosen;
        for (const auto& name : found->second) {
          if ((codec_ = avcodec_find_decoder_by_name(name.c_str()))) {
            chosen = name;
            break;
          }
        }
        if (!codec_) return false;

        codec_ctx_ = avcodec_alloc_context3(codec_);
        if (!codec_ctx_) return false;

        // a few threads keep software decoding at the stream's frame rate, all of them would take cores from a game
        codec_ctx_->thread_count = std::clamp((int)std::thread::hardware_concurrency() / 4, 1, 4);
        if (sliced_stream_) {
          // slices decode side by side inside one frame. Frame threads would hold thread_count - 1 frames back,
          // 50 ms at 60 fps with 4 threads
          codec_ctx_->thread_type = FF_THREAD_SLICE;
          codec_ctx_->flags |= AV_CODEC_FLAG_LOW_DELAY;
        }

        if (chosen == "libdav1d") {
          // a picture out for every frame in: dav1d's frame threads hold frames back otherwise
          av_opt_set_int(codec_ctx_->priv_data, "max_frame_delay", 1, 0);
        }
        if (avcodec_open2(codec_ctx_, codec_, nullptr) == 0) {
          codec_name_ = chosen;

          using_hardware_ = false;
          return true;
        }

        avcodec_free_context(&codec_ctx_);
        codec_ = nullptr;
        return false;

      }

      // The codec of a stream from its first packet. H.264 and HEVC both start with a start code (00 00 01 or
      // 00 00 00 01) and differ in the NAL header after it: HEVC's is two bytes, the second 01 (temporal id 1) with
      // the forbidden and layer bits clear. All of it went to h264 before, so an HEVC stream never decoded. AV1 has
      // no start code, it opens with an OBU header (a temporal delimiter, 0x12)
      std::string detect_codec_from_data(const std::uint8_t* data, std::size_t size) {
        std::size_t header = 0;
        if (size >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1) {
          header = 4;
        }
        else if (size >= 3 && data[0] == 0 && data[1] == 0 && data[2] == 1) {
          header = 3;
        }
        if (header) {
          if (size >= header + 2) {
            std::uint8_t b0 = data[header];
            std::uint8_t b1 = data[header + 1];
            std::uint8_t hevc_type = (b0 >> 1) & 0x3F;
            // only the types a stream starts with (keyframe slices 16-21, parameter sets, delimiter, SEI 32-40): an
            // H.264 SEI (06 01) would pass the bit test alone
            if ((b0 & 0x81) == 0 && b1 == 0x01 && ((hevc_type >= 16 && hevc_type <= 21) || (hevc_type >= 32 && hevc_type <= 40))) {
              return "hevc";
            }
          }
          return "h264";
        }
        if (size >= 2) {
          std::uint8_t obu_type = (data[0] >> 3) & 0x0F;
          if ((data[0] & 0x80) == 0 && obu_type >= 1 && obu_type <= 8) {
            return "av1";
          }
        }
        return "h264";
      }

      libav_decoder_t() {
        packet_ = av_packet_alloc();

      }
      ~libav_decoder_t() {
        close();
        if (packet_) av_packet_free(&packet_);

      }

      bool open() {
        close();
        frame_ = av_frame_alloc();

        if (!frame_) return false;

        hw_frame_ = av_frame_alloc();
        if (!hw_frame_) {
          av_frame_free(&frame_);

          return false;
        }

        if (!cpu_only) {
          init_hardware_acceleration();
        }
        initialized_ = true;
        return true;

      }

      void close() {
        if (sws_ctx_) {
          sws_freeContext(sws_ctx_);

          sws_ctx_ = nullptr;
        }
        if (frame_) av_frame_free(&frame_);
        if (hw_frame_) av_frame_free(&hw_frame_);

        if (codec_ctx_) {
          if (codec_ctx_->hw_device_ctx) av_buffer_unref(&codec_ctx_->hw_device_ctx);
          avcodec_free_context(&codec_ctx_);

        }
        if (hw_device_ctx_) av_buffer_unref(&hw_device_ctx_);

        initialized_ = false;
        using_hardware_ = false;
        decode_failures_ = 0;
        codec_ = nullptr;

        hw_type_ = AV_HWDEVICE_TYPE_NONE;
        hw_pixel_format_ = AV_PIX_FMT_NONE;
      }

      struct decode_result_t {
        std::vector<std::vector<std::uint8_t>> plane_data;

        std::vector<int> linesize;
        fan::vec2ui image_size {0, 0};
        AVPixelFormat pixel_format = AV_PIX_FMT_NONE;
        bool success = false;
        bool was_hardware_decoded = false;
        // the frame stayed on the GPU: in the slot gpu_frame_hook gave, plane_data is empty
        int gpu_slot = -1;

        std::int64_t pts = 0;
      };

      // Takes a decoded CUDA NV12 frame as it is (planes and pitches are device pointers in cuda_context, valid
      // during the call). Returns the slot it copied the frame into, or -1 to have it downloaded as usual
      std::function<int(void* cuda_context, const std::array<const std::uint8_t*, 2>& planes,
        const std::array<int, 2>& pitches, fan::vec2ui size)> gpu_frame_hook;

      std::vector<decode_result_t> decode_packet(
        const std::uint8_t* data,
        std::size_t size,
        const std::string& forced_codec,
        bool to_rgba = true,
        fan::vec2ui target_size = {0, 0},
        codec_config_t::scaling_quality_e quality = codec_config_t::SCALING_FAST);

      bool has_hardware_support() const {
        return hw_device_ctx_ != nullptr;

      }

      std::string get_hardware_type_string() const {
        if (!using_hardware_) return "Software";

        switch (hw_type_) {
        case AV_HWDEVICE_TYPE_CUDA: return "NVIDIA CUDA";
        case AV_HWDEVICE_TYPE_QSV: return "Intel QuickSync";

        case AV_HWDEVICE_TYPE_VAAPI: return "VAAPI";
        case AV_HWDEVICE_TYPE_DXVA2: return "DirectX VA 2.0";
        case AV_HWDEVICE_TYPE_D3D11VA: return "DirectX VA 11";

        case AV_HWDEVICE_TYPE_VIDEOTOOLBOX: return "Apple VideoToolbox";
        default: return "Unknown Hardware";
        }
      }

      bool force_software_decoding(const std::string& codec_type = "h264") {
        if (codec_ctx_) {
          avcodec_free_context(&codec_ctx_);

          codec_ = nullptr;
        }
        using_hardware_ = false;
        return find_and_init_sw_decoder(codec_type);

      }

      void flush() {
        if (codec_ctx_) {
          avcodec_flush_buffers(codec_ctx_);
        }
      }

      static std::vector<std::string> get_available_hw_decoders() {
        std::vector<std::string> available;

        auto hw_decoders = get_hw_decoder_names();
        for (const auto& [codec, decoders] : hw_decoders) {
          for (const auto& decoder : decoders) {
            if (avcodec_find_decoder_by_name(decoder.c_str())) available.push_back(decoder);

          }
        }
        return available;

      }
    };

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
  }
  void avcc_to_annexb(const uint8_t* src, size_t src_size, std::vector<uint8_t>& out) {
    out.clear();

    size_t pos = 0;

    while (pos + 4 <= src_size) {
      uint32_t nal_size =
        (uint32_t(src[pos]) << 24) |

        (uint32_t(src[pos + 1]) << 16) |
        (uint32_t(src[pos + 2]) << 8) |
        (uint32_t(src[pos + 3]));

      pos += 4;

      if (nal_size == 0 || pos + nal_size > src_size)
        break;

      out.insert(out.end(), {0x00,0x00,0x00,0x01});
      out.insert(out.end(), src + pos, src + pos + nal_size);

      pos += nal_size;

    }
  }

  struct mp4_demuxer_t {
    AVFormatContext* fmt = nullptr;
    int video_stream = -1;
    std::vector<std::uint8_t> sps_pps_;
    bool sps_pps_sent_ = false;
    int nal_length_size_ = 4;

    bool open(const char* path) {
      close();
      if (avformat_open_input(&fmt, path, nullptr, nullptr) < 0) return false;
      if (avformat_find_stream_info(fmt, nullptr) < 0) return false;

      for (unsigned i = 0; i < fmt->nb_streams; ++i) {
        if (fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
          video_stream = static_cast<int>(i);
          extract_extradata_();
          return true;
        }
      }
      return false;
    }

    f32_t get_fps() const {
      if (!fmt || video_stream < 0) return 30.f;
      AVRational rate = fmt->streams[video_stream]->avg_frame_rate;
      if (rate.den == 0) {
        rate = fmt->streams[video_stream]->r_frame_rate;
      }
      if (rate.den == 0) return 30.f;
      return static_cast<f32_t>(rate.num) / static_cast<f32_t>(rate.den);
    }

    f64_t get_stream_time_base() {
      return static_cast<f64_t>(fmt->streams[video_stream]->time_base.num) /
        fmt->streams[video_stream]->time_base.den;
    }

    f32_t get_duration() const {
      if (!fmt) return 0.f;
      return static_cast<f32_t>(fmt->duration) / AV_TIME_BASE;
    }

    f64_t get_time_base() const {
      if (!fmt || video_stream < 0) return 0.0;
      return av_q2d(fmt->streams[video_stream]->time_base);
    }

    fan::vec2ui get_video_size() const {
      if (!fmt || video_stream < 0) return {1920, 1080};
      auto* par = fmt->streams[video_stream]->codecpar;
      return {(std::uint32_t)par->width, (std::uint32_t)par->height};
    }

    bool seek(f32_t target_seconds) {
      if (!fmt || video_stream < 0) return false;
      AVRational tb = fmt->streams[video_stream]->time_base;
      std::int64_t target_ts = av_rescale_q(
        static_cast<std::int64_t>(target_seconds * AV_TIME_BASE),
        AV_TIME_BASE_Q,
        tb
      );
      sps_pps_sent_ = false;
      return av_seek_frame(fmt, video_stream, target_ts, AVSEEK_FLAG_BACKWARD) >= 0;
    }

    void close() {
      if (fmt) {
        avformat_close_input(&fmt);
        fmt = nullptr;
      }
      video_stream = -1;
      sps_pps_.clear();
      sps_pps_sent_ = false;
    }

    // Returns false on EOF or error
    bool read_raw_packet(std::vector<std::uint8_t>& out, std::int64_t& pts) {
      out.clear();
      pts = std::numeric_limits<std::int64_t>::min();
      AVPacket pkt;
      av_init_packet(&pkt);
      while (av_read_frame(fmt, &pkt) >= 0) {
        if (pkt.stream_index == video_stream) {
          pts = pkt.pts != AV_NOPTS_VALUE ? pkt.pts : pkt.dts;
          out.assign(pkt.data, pkt.data + pkt.size);
          av_packet_unref(&pkt);
          return true;
        }
        av_packet_unref(&pkt);
      }
      return false;
    }

    AVCodecID get_codec_id() const {
      if (!fmt || video_stream < 0) return AV_CODEC_ID_NONE;
      return fmt->streams[video_stream]->codecpar->codec_id;
    }

    bool read_annexb_packet(std::vector<std::uint8_t>& out, std::int64_t& pts) {
      out.clear();
      pts = std::numeric_limits<std::int64_t>::min();

      if (!sps_pps_sent_ && !sps_pps_.empty()) {
        out = sps_pps_;
        sps_pps_sent_ = true;
        return true;
      }

      AVPacket pkt;
      av_init_packet(&pkt);

      while (av_read_frame(fmt, &pkt) >= 0) {
        if (pkt.stream_index == video_stream) {
          pts = pkt.pts != AV_NOPTS_VALUE ? pkt.pts : pkt.dts;
          avcc_to_annexb_(pkt.data, pkt.size, out);
          av_packet_unref(&pkt);
          return !out.empty();
        }
        av_packet_unref(&pkt);
      }
      return false;
    }

    bool needs_annexb() const {
      auto id = get_codec_id();
      return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC;
    }

    std::string get_codec_name() const {
      switch (get_codec_id()) {
      case AV_CODEC_ID_H264: return "h264";
      case AV_CODEC_ID_HEVC: return "hevc";
      case AV_CODEC_ID_VP8:  return "vp8";
      case AV_CODEC_ID_VP9:  return "vp9";
      case AV_CODEC_ID_AV1:  return "av1";
      default:               return "h264";
      }
    }

  private:
    void extract_extradata_();


    void avcc_to_annexb_(
      const uint8_t* src,
      size_t src_size,
      std::vector<uint8_t>& out) {
      out.clear();
      out.reserve(src_size + src_size / 4 + 64);
      size_t pos = 0;

      while (pos + nal_length_size_ <= src_size) {
        uint32_t nal_size = 0;
        for (int i = 0; i < nal_length_size_; ++i) {
          nal_size = (nal_size << 8) | src[pos + i];
        }

        pos += nal_length_size_;
        if (nal_size == 0 || pos + nal_size > src_size) {
          break;
        }

        out.insert(out.end(), {0x00,0x00,0x00,0x01});
        out.insert(out.end(), src + pos, src + pos + nal_size);
        pos += nal_size;
      }
    }
  };

}
#endif

#endif
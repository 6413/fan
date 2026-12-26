module;

#include <webgpu/webgpu.h>

export module fan.web.video;

import std;
import fan.types;
import fan.types.vector;

export namespace fan::web {

  // "h264", "hevc" or "av1" when the packet starts a stream (it carries the parameter sets), else empty.
  // H.264 and HEVC are annex b, AV1 a temporal unit, as the encoders of fan.graphics.video.codec give them
  std::string detect_codec(std::span<const std::uint8_t> packet);

  // The browser's own decoder (WebCodecs, on the graphics card where the browser has one for the codec), with its
  // pictures in a WebGPU texture the gui can draw. No thread: the browser calls back between the frames.
  // The codec is read from the keyframes, so a stream that changes it goes on with its next one
  struct video_decoder_t {
    struct state_t;

    video_decoder_t();
    ~video_decoder_t();
    video_decoder_t(const video_decoder_t&) = delete;
    video_decoder_t& operator=(const video_decoder_t&) = delete;

    // false without WebCodecs: an old browser, or a page that is neither https nor localhost
    static bool supported();

    // number: the caller's own for the packet, picture_number() gives it back with its picture. False when the packet
    // was skipped (a keyframe is waited for, or too many wait in the browser): no picture will come of it
    bool decode(std::span<const std::uint8_t> packet, bool keyframe, std::uint64_t number = 0);
    // the number of the packet the newest picture is of, right already in on_picture
    std::uint64_t picture_number() const;
    // puts the newest decoded picture into the texture, true when there was a new one. Call once a frame
    // srgb: its view gives linear colour, for a canvas drawn through sRGB
    bool update(WGPUDevice device, bool srgb = false);
    // forgets the stream and its picture, the next one starts with a keyframe
    void reset();

    // the stream can't go on without a keyframe: ask the sender for one. True once for each time
    bool take_keyframe_request();

    // null before the first picture. The gui draws it like any other texture
    WGPUTextureView view() const;
    fan::vec2ui size() const;
    std::uint64_t frames() const;
    // "av01.0.09M.08" and so on, empty until a decoder is open
    std::string codec() const;
    // why there is no picture, empty when nothing is wrong
    std::string error() const;
    // for looking into a slow stream: what the browser's decoder has waiting and how long a picture takes in it (the
    // slowest since the last time asked), and what was skipped
    struct debug_t {
      int queue = 0, queue_peak = 0;
      f64_t slowest_ms = 0;
      std::uint64_t given = 0, pictures = 0;
      std::uint64_t skipped_full = 0; // thrown away with a full queue, up to the next keyframe
      int way = 0;                    // how they get to the graphics card: 0 directly, 1 over a canvas, 2 as planes
      std::uint64_t skipped_key = 0;  // came while a keyframe was waited for
      std::uint64_t errors = 0;
      bool hardware = false; // the graphics card's decoder asked for: the browser does not say what it uses
      std::string flashes; // pictures that were bright or dark for a moment, see fan_web_js_picture_watch
    };
    debug_t take_debug();

    // each decoded picture as it comes, also those too fast to be drawn: an emscripten::EM_VAL of the browser's
    // VideoFrame, valid during the call (for picture in picture, or a recording)
    std::function<void(void* frame)> on_picture;

    // the callbacks of the browser hold on to it, they can come after the decoder is gone
    std::shared_ptr<state_t> state;
  };
}

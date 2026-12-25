// Plays a raw stream (annex b H.264 or HEVC, or AV1 in length-prefixed packets) with the browser's own decoder.
// The clip is packets in a file: [size u32][keyframe u8][data], read from clip.bin next to the page
#include <emscripten.h>
#include <webgpu/webgpu.h>

import std;
import fan;

using namespace fan::graphics;

struct player_t {
  engine_t engine;
  fan::web::video_decoder_t video;
  std::vector<std::uint8_t> clip;
  std::size_t at = 0;
  f64_t next = 0, started = 0, fps_at = 0;
  std::uint64_t fps_frames = 0, sent = 0;
  f32_t fps = 0, slowest = 0;
  bool failed = false;

  void load(const char* url) {
    emscripten_async_wget_data(url, this, [](void* p, void* data, int size) {
      auto* self = static_cast<player_t*>(p);
      auto* bytes = static_cast<std::uint8_t*>(data);
      self->clip.assign(bytes, bytes + size);
    }, [](void* p) { static_cast<player_t*>(p)->failed = true; });
  }
  void feed() {
    while (!clip.empty() && engine.time >= next) {
      if (at + 5 > clip.size()) {
        at = 0;
      }
      std::uint32_t size;
      std::memcpy(&size, clip.data() + at, 4);
      bool key = clip[at + 4];
      video.decode(std::span(clip).subspan(at + 5, size), key);
      at += 5 + size;
      ++sent;
      next = (next == 0 || engine.time - next > 0.25 ? engine.time : next) + 1.0 / 60.0;
    }
  }
  void frame() {
    feed();
    video.update(engine.device);
    slowest = std::max(slowest, (f32_t)engine.delta_time * 1000.f);
    if (engine.time - fps_at >= 1) {
      fps = (f32_t)((video.frames() - fps_frames) / (engine.time - fps_at));
      std::println("codec {} size {}x{} fps {:.1f} sent {} shown {} slowest frame {:.0f} ms error '{}'", video.codec(),
        video.size().x, video.size().y, fps, sent, video.frames(), slowest, video.error());
      fps_at = engine.time;
      fps_frames = video.frames();
      slowest = 0;
    }
    gui::set_next_window_size(fan::vec2(1000, 640));
    gui::begin("video");
    gui::text(failed ? "clip.bin is missing" : video.error().empty() ? video.codec() : video.error());
    gui::text("fps: " + std::to_string((int)(fps + 0.5f)));
    if (video.view()) {
      gui::image((gui::texture_id_t)(std::uintptr_t)video.view(), fan::vec2(960, 540));
    }
    gui::end();
  }
};

int main() {
  static player_t player;
  player.load("clip.bin");
  player.engine.loop([] { player.frame(); });
}

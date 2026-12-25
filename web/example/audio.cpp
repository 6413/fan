// fan.audio.stream in a page: opus there and back, a soft tone through live_player_t, and the microphone's level
#include <coroutine>
#include <fan/web/audio_web.h>
import std;
import fan;

namespace gui = fan::graphics::gui;

struct app_t {
  void feed() {
    // like packets of a stream: 20 ms at a time, as they are due
    f64_t now = fan::event::now() / 1e9;
    if (!started_at) {
      started_at = now;
    }
    for (; sent * 0.02 < now - started_at; ++sent) {
      std::array<f32_t, fan::audio::stream_frame_size * 2> pcm;
      for (std::uint32_t i = 0; i < fan::audio::stream_frame_size; ++i) {
        pcm[i * 2] = pcm[i * 2 + 1] = std::sin((sent * fan::audio::stream_frame_size + i) * 440.0 * 2 * std::numbers::pi / 48000.0) * 0.1f;
      }
      player.push(pcm.data(), fan::audio::stream_frame_size);
    }
  }
  // two seconds of a tone, encoded and decoded: how much of it comes back, and how long a packet takes
  void codec(bool voice) {
    constexpr std::uint32_t frames = fan::audio::stream_frame_size;
    fan::audio::opus_encoder_t encoder;
    fan::audio::opus_decoder_t decoder;
    if (!encoder.open(64000, voice) || !decoder.open()) {
      std::printf("FAIL opus does not open\n");
      return;
    }
    std::vector<f32_t> in, out;
    std::uint8_t packet[fan::audio::stream_max_packet];
    std::size_t bytes = 0;
    auto begin = fan::event::now();
    for (int p = 0; p < 100; ++p) {
      f32_t pcm[frames * 2], back[frames * 2];
      for (std::uint32_t i = 0; i < frames; ++i) {
        f64_t t = (p * frames + i) * 2 * std::numbers::pi / 48000.0;
        pcm[i * 2] = pcm[i * 2 + 1] = (std::sin(t * 300) + std::sin(t * 1100) * 0.5) * 0.2f;
      }
      std::int32_t size = encoder.encode(pcm, packet, sizeof(packet));
      std::int32_t got = size > 0 ? decoder.decode(packet, size, back) : -1;
      if (got != (std::int32_t)frames) {
        std::printf("FAIL opus packet %d: %d bytes, %d frames\n", p, size, got);
        return;
      }
      bytes += size;
      in.insert(in.end(), pcm, pcm + frames * 2);
      out.insert(out.end(), back, back + frames * 2);
    }
    f64_t took = (fan::event::now() - begin) / 1e6 / 100;
    // the codec delays the sound a little: the best match within 20 ms. Voice filters the lows, on the desktop it
    // gets the same 0.977
    f64_t best = 0;
    for (std::size_t delay = 0; delay < frames; ++delay) {
      f64_t both = 0, a = 0, b = 0;
      for (std::size_t i = frames * 10; i + delay < frames * 60; ++i) {
        f64_t x = in[i * 2], y = out[(i + delay) * 2];
        both += x * y, a += x * x, b += y * y;
      }
      best = std::max(best, both / std::sqrt(a * b + 1e-12));
    }
    f32_t lost[frames * 2];
    bool concealed = decoder.conceal(lost) == (std::int32_t)frames;
    std::printf("%s opus %s: match %.4f, %d kbps, %.2f ms a packet there and back, lost packet %s\n", best > (voice ? 0.97 : 0.99) && concealed ? "PASS" : "FAIL",
      voice ? "voice" : "sound", best, (int)(bytes * 8 / 2 / 1000), took, concealed ? "concealed" : "not concealed");
  }
  fan::event::task_t run() {
    codec(true);
    codec(false);
    player.start();
    bool asked = microphone.start([this](const f32_t* pcm, std::uint32_t frames) {
      heard += frames;
      loudest = std::max(loudest.load(), *std::max_element(pcm, pcm + frames * 2));
    });
    std::atomic<int> worked = 0;
    bool answer = co_await fan::event::run_on_thread([&] {
      worked = 1;
      return !worked.is_lock_free() ? false : true;
    });
    std::printf("%s a thread ran and answered\n", answer && worked ? "PASS" : "FAIL");
    // the first second: the browser starts its audio thread
    for (int i = 0; i < 8; ++i) {
      auto before = fan::web_audio::stats();
      auto heard_before = heard.load();
      for (int k = 0; k < 100; ++k) {
        feed();
        co_await fan::co_sleep(10);
      }
      auto after = fan::web_audio::stats();
      std::printf("second %d: played %d, missed %d, recorded %d, buffered %u, loudest %.3f\n", i, (int)(after.played - before.played),
        (int)(after.missed - before.missed), (int)(heard - heard_before), player.get_buffered_frames(), loudest.load());
    }
    auto all = fan::audio::get_microphone_devices();
    std::printf("asked %d, running %d, error '%s', %d microphones: %s\n", asked, microphone.is_running(), microphone.get_error().c_str(),
      (int)all.size(), all.back().name.c_str());
    microphone.stop();
    player.stop();
    auto before = fan::web_audio::stats();
    co_await fan::co_sleep(300);
    auto after = fan::web_audio::stats();
    std::printf("%s silent after stop\n", after.played == before.played && after.recorded == before.recorded ? "PASS" : "FAIL");
    player.start();
    co_await fan::co_sleep(300);
    std::printf("%s plays again after stop\n", fan::web_audio::stats().played > after.played ? "PASS" : "FAIL");
  }

  fan::audio::live_player_t player;
  fan::audio::microphone_capture_t microphone;
  std::atomic<std::uint64_t> heard = 0;
  std::atomic<f32_t> loudest = 0;
  f64_t started_at = 0;
  std::uint64_t sent = 0;
};

int main() {
  fan::graphics::engine_t engine;
  static app_t app;
  static auto task = app.run();
  engine.loop([&] {
    gui::set_next_window_pos(20);
    if (gui::begin("fan.audio.stream", nullptr, gui::window_flags_always_auto_resize)) {
      gui::text("microphone " + std::to_string(app.microphone.get_level()));
    }
    gui::end();
  });
}

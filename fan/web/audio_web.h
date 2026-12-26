#pragma once

#include <cstdint>

// Sound output and microphones of a page, under fan.audio.stream: 48 kHz stereo floats, like the desktop devices.
// The callbacks run on a thread of their own, a few milliseconds ahead of the browser's audio thread, so drawing a slow
// frame doesn't interrupt the sound. Needs a web build with threads (web/build.py --threads)
namespace fan::web_audio {
  struct device_t;
  using play_t = void (*)(void* user, float* out, std::uint32_t frames);
  using record_t = void (*)(void* user, const float* in, std::uint32_t frames);
  // on the main thread: the microphone was refused or is gone. The device is still there to close
  using failed_t = void (*)(void* user, const char* reason);

  // null when this page can't: no threads, or all devices in use. device_id "" is the browser's default. The browser
  // starts sound only after the first click or key on the page, until then nothing is taken from play
  device_t* open_output(play_t play, void* user, const char* device_id);
  // the browser asks the person first, sound comes in once they allow it
  device_t* open_microphone(record_t record, failed_t failed, void* user, const char* device_id);
  // the sound of the screen, window or tab the page shares (fan.graphics.video.screen): silence while there is none,
  // or when the person left its sound out
  device_t* open_shared_screen(record_t record, void* user);
  // no callback runs after it returns
  void close(device_t* device);

  // the devices the browser tells of so far, names only after a microphone was allowed. add is called for each
  void list(bool microphones, void* user, void (*add)(void* user, const char* id, const char* name));
  // grows each time the browser told of its devices, list may bring others then
  std::uint32_t list_version();
  // what "" is for outputs, "" again for the browser's own default
  void set_default_output(const char* device_id);

  struct stats_t {
    std::uint64_t played; // frames the browser took from open outputs
    std::uint64_t missed; // of those, silence because they weren't ready
    std::uint64_t recorded;
  };
  stats_t stats();
  // "name\tvalue\n" lines about every open device and what the browser did to them. To free, may be null
  char* debug();
}

// The browser's part of audio/midi_input.h (Web MIDI). The browser asks the user once, at the first open and not
// for a list, and only gives it to a page over https or from this computer. The page's thread gets the notes and calls back
#if defined(FAN_WEB_ENGINE)

#include <fan/audio/midi_input.h>

#include <emscripten.h>

#include <algorithm>

EM_JS_DEPS(fan_web_midi, "$stringToNewUTF8");

EM_JS(void, fan_web_js_midi, (int on), {
  const m = Module.fanMidi || (Module.fanMidi = {});
  m.on = on;
  const look = () => {
    const names = [];
    for (const input of m.access.inputs.values()) {
      if (input.state != 'connected') continue;
      names.push(input.name || 'MIDI');
      input.onmidimessage = m.on ? e => {
        const d = e.data;
        if (d.length && d[0] >= 0x80 && d[0] < 0xf0) _fan_web_midi(d[0], d[1] || 0, d[2] || 0);
      } : null;
    }
    const text = stringToNewUTF8(names.join('\n'));
    _fan_web_midi_devices(text, names.length);
    _free(text);
  };
  if (m.access) return look();
  if (m.asked) return;
  const ask = () => {
    if (m.asked) return;
    m.asked = true;
    navigator.requestMIDIAccess().then(access => {
      m.access = access;
      access.onstatechange = look;
      look();
    }, e => console.log('midi: not allowed: ' + e)).finally(() => _fan_web_midi_asks(0));
  };
  if (!navigator.requestMIDIAccess) {
    m.asked = true;
    return console.log('midi: this browser has none, or the page is not over https');
  }
  if (on) return ask();
  if (m.looked) return;
  m.looked = true;
  // allowed before: no question comes
  const known = navigator.permissions ? navigator.permissions.query({ name: 'midi' }) : Promise.reject();
  known.then(p => p.state, () => 'prompt').then(state => {
    if (state == 'granted') ask();
    else if (state == 'prompt' && !m.asked) _fan_web_midi_asks(1);
  });
});

namespace fan::audio::midi_os {
  static std::mutex mutex;
  static callback_t callback;
  static std::string names;
  static std::size_t count = 0;
  static bool wanted = false, asks = false;

  static void look() {
    bool on;
    {
      std::lock_guard<std::mutex> lock(mutex);
      on = wanted;
    }
    MAIN_THREAD_ASYNC_EM_ASM({ fan_web_js_midi($0); }, on);
  }

  std::vector<std::string> devices() {
    look();
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<std::string> out;
    for (std::size_t at = 0; at < names.size(); ) {
      std::size_t end = std::min(names.find('\n', at), names.size());
      out.push_back(names.substr(at, end - at));
      at = end + 1;
    }
    return out;
  }
  bool asks_first() {
    std::lock_guard<std::mutex> lock(mutex);
    return asks;
  }
  // none yet while the user is asked: whoever wants it tries again
  std::size_t open(callback_t cb) {
    std::size_t there;
    {
      std::lock_guard<std::mutex> lock(mutex);
      callback = std::move(cb);
      wanted = true;
      there = count;
    }
    look();
    return there;
  }
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      callback = nullptr;
      if (!std::exchange(wanted, false)) {
        return;
      }
    }
    look();
  }
}

extern "C" {
  EMSCRIPTEN_KEEPALIVE void fan_web_midi(int status, int data1, int data2) {
    fan::audio::midi_os::callback_t cb;
    {
      std::lock_guard<std::mutex> lock(fan::audio::midi_os::mutex);
      cb = fan::audio::midi_os::callback;
    }
    if (cb) {
      cb((std::uint8_t)status, (std::uint8_t)(data1 & 127), (std::uint8_t)(data2 & 127));
    }
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_midi_asks(int asks) {
    std::lock_guard<std::mutex> lock(fan::audio::midi_os::mutex);
    fan::audio::midi_os::asks = asks != 0;
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_midi_devices(const char* text, int count) {
    std::lock_guard<std::mutex> lock(fan::audio::midi_os::mutex);
    fan::audio::midi_os::names = text;
    fan::audio::midi_os::count = (std::size_t)count;
  }
}

#endif

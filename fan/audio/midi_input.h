#pragma once

// Live MIDI capture: every connected input device is opened and each short channel message is handed to the callback,
// keep it quick. Windows uses WinMM (the callback comes on its own thread), Linux the kernel's sequencer
// (midi_input_linux.cpp, the callback comes inside wait), a browser Web MIDI (web/engine/midi_web.cpp, on the page's thread)

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <mmsystem.h>
  #pragma comment(lib, "winmm.lib")
#endif

#if !defined(_WIN32)
namespace fan::audio::midi_os {
  using callback_t = std::function<void(std::uint8_t, std::uint8_t, std::uint8_t)>;
  std::vector<std::string> devices();
  std::size_t open(callback_t cb);
  void close();
  bool asks_first();
  #if defined(__linux__)
  // plays what comes, until ms went by or wake was called from another thread. All others on the thread that waits
  void wait(int ms);
  void wake();
  // the kernel's events to messages
  void play_events(const unsigned char* data, std::size_t size, const callback_t& cb);
  #endif
}
#endif

namespace fan::audio {
  struct midi_input_t {
    // status, data1, data2 of a channel voice message (0x80..0xEF)
    using callback_t = std::function<void(std::uint8_t, std::uint8_t, std::uint8_t)>;

    midi_input_t() = default;
    midi_input_t(const midi_input_t&) = delete;
    midi_input_t& operator=(const midi_input_t&) = delete;
    ~midi_input_t() { close(); }

#if defined(_WIN32)
    static bool asks_first() { return false; }
    static std::vector<std::string> list_devices() {
      std::vector<std::string> names;
      UINT count = midiInGetNumDevs();
      for (UINT i = 0; i < count; ++i) {
        MIDIINCAPSA caps{};
        if (midiInGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
          names.push_back(caps.szPname);
        }
      }
      return names;
    }

    // opens every input device and returns how many started
    std::size_t open(callback_t cb) {
      close();
      {
        std::lock_guard<std::mutex> lock(mutex);
        callback = std::move(cb);
      }
      UINT count = midiInGetNumDevs();
      for (UINT i = 0; i < count; ++i) {
        HMIDIIN handle = nullptr;
        if (midiInOpen(&handle, i, (DWORD_PTR)&proc, (DWORD_PTR)this, CALLBACK_FUNCTION) != MMSYSERR_NOERROR) {
          continue;
        }
        if (midiInStart(handle) != MMSYSERR_NOERROR) {
          midiInClose(handle);
          continue;
        }
        devices.push_back(handle);
      }
      return devices.size();
    }

    void close() {
      for (HMIDIIN handle : devices) {
        midiInStop(handle);
        midiInReset(handle);
        midiInClose(handle);
      }
      devices.clear();
      std::lock_guard<std::mutex> lock(mutex);
      callback = nullptr;
    }

    bool is_open() const { return !devices.empty(); }

  private:
    static void CALLBACK proc(HMIDIIN, UINT message, DWORD_PTR instance, DWORD_PTR param1, DWORD_PTR) {
      if (message != MIM_DATA) {
        return;
      }
      auto* self = (midi_input_t*)instance;
      std::uint8_t status = (std::uint8_t)(param1 & 0xFF);
      if (status < 0x80 || status >= 0xF0) { // system messages (clock, active sensing...) aren't played
        return;
      }
      callback_t cb;
      {
        std::lock_guard<std::mutex> lock(self->mutex);
        cb = self->callback;
      }
      if (cb) {
        cb(status, (std::uint8_t)((param1 >> 8) & 0x7F), (std::uint8_t)((param1 >> 16) & 0x7F));
      }
    }

    std::vector<HMIDIIN> devices;
#else
    // one at a time in a program
    static std::vector<std::string> list_devices() { return midi_os::devices(); }
    // the user is asked by the first open, no device is listed before that
    static bool asks_first() { return midi_os::asks_first(); }
    std::size_t open(callback_t cb) {
      std::size_t count = midi_os::open(std::move(cb));
      opened = count > 0;
      return count;
    }
    void close() {
      midi_os::close();
      opened = false;
    }
    bool is_open() const { return opened; }

  private:
    bool opened = false;
#endif
    std::mutex mutex;
    callback_t callback;
  };
}

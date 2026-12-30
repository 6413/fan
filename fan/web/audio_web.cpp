#if defined(FAN_WEB) && defined(FAN_AUDIO_STREAM)

#include "audio_web.h"

#if defined(__EMSCRIPTEN_PTHREADS__)

#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <emscripten/webaudio.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

EM_JS_DEPS(fan_web_audio, "$emscriptenGetAudioObject,$UTF8ToString,$stringToNewUTF8");

// what the browser did to the sound, the last of it, for fan::audio::debug
EM_JS(void, fan_web_js_audio_note, (const char* text), {
  const log = Module.fanAudioLog ??= [];
  log.push([performance.now(), UTF8ToString(text)]);
  if (log.length > 24) log.shift();
});
EM_JS(char*, fan_web_js_audio_debug, (int context), {
  const audio = context && emscriptenGetAudioObject(context);
  const lines = [];
  if (audio) {
    lines.push('Browser sound\t' + audio.state + ', ' + audio.sampleRate + ' Hz, at ' + audio.currentTime.toFixed(1) + ' s, output ' +
      (audio.sinkId ? 'picked' : 'default') + ', delay ' + Math.round(((audio.baseLatency || 0) + (audio.outputLatency || 0)) * 1000) + ' ms');
  }
  for (const [slot, m] of Object.entries(Module.fanMics ?? {})) {
    const t = (m.stream ?? (m.shared && Module.fanDisplay))?.getAudioTracks()[0];
    lines.push((m.shared ? 'Shared sound, browser ' : 'Microphone, browser ') + slot + '\t' + (t ? t.readyState + (t.muted ? ', MUTED by the browser or system' : '') +
      (t.enabled ? '' : ', DISABLED') + (m.source ? ', connected' : ', NOT CONNECTED') : m.shared ? 'no sound shared' : 'waiting for the permission'));
  }
  const now = performance.now();
  for (const [at, text] of Module.fanAudioLog ?? []) {
    lines.push('Sound, ' + ((now - at) / 1000).toFixed(0) + ' s ago\t' + text);
  }
  return stringToNewUTF8(lines.join('\n') + '\n');
});

// sound may start only after the person did something on the page
EM_JS(void, fan_web_js_audio_unlock, (int context), {
  const audio = emscriptenGetAudioObject(context);
  // not only 'suspended': an iPhone's is 'interrupted' after a call
  const resume = () => audio.state != 'running' && audio.state != 'closed' && audio.resume().catch(() => {});
  audio.addEventListener('statechange', () => (Module.fanAudioLog ??= []).push([performance.now(), 'the browser sound is ' + audio.state]));
  for (const event of ['pointerdown', 'pointerup', 'keydown', 'touchend']) {
    document.addEventListener(event, resume, true);
  }
  resume();
});
EM_JS(void, fan_web_js_audio_sink, (int context, const char* id), {
  const audio = emscriptenGetAudioObject(context);
  const wanted = UTF8ToString(id);
  const log = Module.fanAudioLog ??= [];
  // The browser knows the outputs by their id only once the page has a microphone: a picked one is refused until then,
  // so it is asked for again when one opens
  const set = Module.fanSetSink = () => {
    // a picked one that is unplugged: the default until it is back. The ids are empty while the browser doesn't tell them
    const outputs = (Module.fanAudioDevices?.list ?? []).filter(d => d.kind == 'audiooutput' && d.deviceId);
    const to = wanted && outputs.length && !outputs.some(d => d.deviceId == wanted) ? '' : wanted;
    if (audio.setSinkId && (audio.sinkId || '') != to) {
      audio.setSinkId(to).then(() => {
        log.push([performance.now(), 'output changed to ' + (to ? 'the picked one' : wanted ? 'the default, the picked one is gone' : 'the default')]);
        audio.state == 'running' || audio.resume().catch(() => {}); // losing its device may have stopped it
      }).catch(e => log.push([performance.now(), 'output not changed: ' + e.message]));
    }
  };
  set();
});
// Firefox refuses a microphone that isn't at the page's 48 kHz (its bug 1674892). Then it is taken at its own rate by a second
// context and brought to 48 kHz here, on the main thread: a slow frame can be heard, better than no microphone
EM_JS(void, fan_web_js_mic_slow, (), {
  Module.fanMicSlow = (mic, stream, slot, generation) => {
    const own = mic.own = new AudioContext();
    const source = own.createMediaStreamSource(stream);
    const node = own.createScriptProcessor(1024, 2, 2);
    const step = own.sampleRate / 48000;
    const most = Math.ceil(1024 / step) + 2;
    const buffer = mic.buffer = _malloc(most * 8);
    let at = 0; // of the next frame, counted from the last one of the block before
    let last = [0, 0];
    node.onaudioprocess = e => {
      if (mic.closed) return;
      const sides = [e.inputBuffer.getChannelData(0), e.inputBuffer.getChannelData(1)];
      const length = sides[0].length;
      let count = 0;
      for (; at < length && count < most; at += step, ++count) {
        const i = Math.floor(at);
        const part = at - i;
        for (let c = 0; c < 2; ++c) {
          const from = i ? sides[c][i - 1] : last[c];
          HEAPF32[(buffer >> 2) + count * 2 + c] = from + (sides[c][i] - from) * part;
        }
      }
      at -= length;
      last = [sides[0][length - 1], sides[1][length - 1]];
      _fan_web_mic_samples(slot, generation, buffer, count);
    };
    source.connect(node);
    node.connect(own.destination); // it runs only when connected, and gives out silence
    own.resume().catch(() => {});
    (Module.fanAudioLog ??= []).push([performance.now(), 'microphone at ' + own.sampleRate + ' Hz, brought to 48000 by the page']);
    return source;
  };
});
// fan has its own noise suppression, echo cancelling and gain: the browser's would work against them
EM_JS(void, fan_web_js_mic_open, (int context, int node, int slot, int generation, const char* id), {
  const mics = Module.fanMics ??= {};
  const audio = emscriptenGetAudioObject(context);
  const target = emscriptenGetAudioObject(node);
  const wanted = UTF8ToString(id);
  const failed = reason => {
    const text = stringToNewUTF8(reason);
    _fan_web_mic_failed(slot, generation, text);
    _free(text);
  };
  mics[slot] = { generation };
  if (!navigator.mediaDevices) {
    setTimeout(() => failed('the page has to be opened over https to use a microphone'), 0);
    return;
  }
  navigator.mediaDevices.getUserMedia({ audio: {
    deviceId: wanted ? { exact: wanted } : undefined, echoCancellation: false, noiseSuppression: false, autoGainControl: false
  } }).then(stream => {
    const mic = mics[slot];
    if (mic?.generation != generation) {
      stream.getTracks().forEach(t => t.stop()); // closed while the person was asked
      return;
    }
    mic.stream = stream;
    try {
      mic.source = audio.createMediaStreamSource(stream);
      mic.source.connect(target);
    }
    catch (e) {
      if (e.name != 'NotSupportedError') throw e;
      mic.source = Module.fanMicSlow(mic, stream, slot, generation);
    }
    const track = stream.getAudioTracks()[0];
    const log = Module.fanAudioLog ??= [];
    log.push([performance.now(), 'microphone open' + (track.muted ? ', MUTED' : '')]);
    track.onmute = () => log.push([performance.now(), 'microphone MUTED by the browser or system']);
    track.onunmute = () => log.push([performance.now(), 'microphone no longer muted']);
    track.onended = () => {
      log.push([performance.now(), 'microphone ended']);
      mics[slot] == mic && failed('the microphone was disconnected');
    };
    audio.resume();
    Module.fanSetSink?.();
    Module.fanAudioDevices?.refresh();
  }).catch(e => mics[slot]?.generation == generation &&
    failed(e.name == 'NotAllowedError' ? 'the microphone is not allowed for this page' :
      e.name == 'NotFoundError' || e.name == 'OverconstrainedError' ? 'the microphone was not found' : e.message));
});
EM_JS(void, fan_web_js_shared_open, (int context, int node, int slot, int generation), {
  const audio = emscriptenGetAudioObject(context);
  const target = emscriptenGetAudioObject(node);
  const mic = (Module.fanMics ??= {})[slot] = { generation };
  mic.shared = () => {
    mic.source?.disconnect();
    mic.source = null;
    const tracks = Module.fanDisplay?.getAudioTracks() ?? [];
    if (tracks.length) {
      mic.source = audio.createMediaStreamSource(new MediaStream(tracks));
      mic.source.connect(target);
      audio.resume();
    }
  };
  // the screen capture calls it when a screen is shared or no more
  Module.fanDisplayChanged = () => Object.values(Module.fanMics).forEach(m => m.shared?.());
  mic.shared();
});
EM_JS(void, fan_web_js_mic_close, (int slot), {
  const mic = Module.fanMics?.[slot];
  if (mic) {
    delete Module.fanMics[slot];
    mic.closed = true;
    mic.source?.disconnect();
    mic.own?.close();
    mic.buffer && _free(mic.buffer);
    mic.stream?.getTracks().forEach(t => { t.onended = null; t.stop(); });
  }
});
// asked for once, and again when something is plugged in. field: 0 id, 1 name
EM_JS(char*, fan_web_js_audio_device, (int microphones, int index, int field), {
  let all = Module.fanAudioDevices;
  if (!all) {
    all = Module.fanAudioDevices = { list: [], refresh: () => navigator.mediaDevices?.enumerateDevices().then(l => {
      all.list = l;
      Module.fanDevicesVersion = (Module.fanDevicesVersion ?? 0) + 1;
      Module.fanSetSink?.(); // a picked output that was refused, or is plugged in again
    }).catch(() => {}) };
    navigator.mediaDevices?.addEventListener('devicechange', all.refresh);
    // allowed in the address bar, without a microphone opened. Not every browser can be asked
    navigator.permissions?.query({ name: 'microphone' }).then(p => { p.onchange = all.refresh; }).catch(() => {});
    all.refresh();
  }
  const kind = microphones ? 'audioinput' : 'audiooutput';
  const d = all.list.filter(d => d.kind == kind && d.deviceId && d.deviceId != 'default' && d.deviceId != 'communications')[index];
  return d ? stringToNewUTF8(field ? d.label || (microphones ? 'Microphone ' : 'Output ') + (index + 1) : d.deviceId) : 0;
});
EM_JS(int, fan_web_js_devices_version, (), { return Module.fanDevicesVersion ?? 0; });

namespace fan::web_audio {
  constexpr std::uint32_t channels = 2;
  constexpr std::uint32_t period = 480;
  constexpr std::uint32_t ring_frames = 8192;
  // This much is made ahead of the browser's audio thread. The browser asks for 128 frames at a time, but for as many of
  // them in a row as the sound device takes at once: 1024 is common, some take 4096. With less than that ready every one
  // of the device's blocks ended in a hole, heard as a buzz. It starts with enough for 1024 and grows when it was short
  constexpr std::uint32_t ahead_first = period * 4;
  constexpr std::uint32_t ahead_most = period * 11;
  constexpr std::uint32_t ahead_step = 1024;            // the most it grows for one shortage: a page that hung is no reason
  constexpr std::uint32_t ahead_calm = 48000 * 60;      // this long without one, and it goes back a period
  constexpr std::uint32_t fade_frames = 64;
  constexpr int device_count = 8;

  // one side writes, the other reads. Devices are used again and never freed: the browser's audio thread may be in
  // one at any time, and it must not wait for a lock
  struct device_t {
    int slot = 0;
    bool microphone = false;
    bool shared = false;         // the shared screen's sound in place of a microphone
    bool used = false;           // main thread
    bool has_node = false;       // main thread
    int node = 0;
    int generation = 0;
    std::string id;
    play_t play = nullptr;       // under the lock
    record_t record = nullptr;   // under the lock
    failed_t failed = nullptr;
    void* user = nullptr;
    std::atomic<bool> open {false};
    std::atomic<std::uint32_t> written {0}, read {0};
    std::atomic<std::uint32_t> skipped {0};  // blocks of the microphone with no room left for them
    std::atomic<double> served {0};          // when a callback last ran
    std::atomic<std::uint32_t> ahead {ahead_first};
    // the browser's audio thread
    std::uint32_t shortage = 0;              // frames missing since it ran out, 0: it didn't
    std::uint32_t calm = 0;                  // frames since then
    std::uint32_t ahead_least = ahead_first; // going below this ran out
    bool lowered = false;
    bool sounding = false;
    std::uint32_t first = 0;                 // written when it was opened
    float last[channels] {};
    float ring[ring_frames * channels] {};
  };

  static device_t devices[device_count];
  static std::mutex lock;        // callbacks are running
  static std::atomic<std::uint32_t> signal {0};
  static std::atomic<std::uint64_t> played {0}, missed {0}, recorded {0};
  static EMSCRIPTEN_WEBAUDIO_T context = 0;
  static bool worklet_ready = false;
  static std::string default_output;      // main thread
  alignas(16) static std::uint8_t worklet_stack[64 * 1024];

  // a program's own thread opens and closes them too, the browser's objects are the page's
  template <typename F>
  static auto on_page(F f) {
    using result_t = decltype(f());
    if (emscripten_is_main_runtime_thread()) {
      return f();
    }
    struct call_t {
      F& f;
      result_t result {};
    } call {f};
    emscripten_proxy_sync(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), [](void* p) {
      auto& c = *(call_t*)p;
      c.result = c.f();
    }, &call);
    return call.result;
  }

  static void wake() {
    signal.fetch_add(1, std::memory_order_release);
    __builtin_wasm_memory_atomic_notify(reinterpret_cast<int*>(&signal), 1);
  }

  // how much to have ready from now on, after a block that lacked some of its frames or none. The browser's audio thread
  static std::uint32_t keep_ahead(device_t& d, std::uint32_t frames, std::uint32_t lacking) {
    std::uint32_t ahead = d.ahead.load(std::memory_order_relaxed), before = ahead;
    // nothing came yet: the device was just opened
    if (d.written.load(std::memory_order_relaxed) == d.first) {
      return ahead;
    }
    if (lacking) {
      if (!d.shortage && d.calm < 48000 && d.lowered) {
        d.ahead_least = ahead + period; // it was made less a moment ago, and that was too little
      }
      d.lowered = false;
      ahead += std::min(lacking, ahead_step - std::min(d.shortage, ahead_step));
      d.shortage += lacking;
      d.calm = 0;
    }
    else {
      d.shortage = 0;
      d.calm += frames;
      if (d.calm >= ahead_calm) {
        d.calm = 0;
        if (ahead >= d.ahead_least + period) {
          ahead -= period;
          d.lowered = true;
        }
      }
    }
    ahead = std::min(ahead, ahead_most);
    if (ahead != before) {
      d.ahead.store(ahead, std::memory_order_relaxed);
    }
    return ahead;
  }

  // the browser's audio thread, 128 frames at a time
  static bool process(int input_count, const AudioSampleFrame* inputs, int output_count, AudioSampleFrame* outputs, int, const AudioParamFrame*, void* user) {
    auto& d = *(device_t*)user;
    if (d.microphone) {
      for (int i = 0; i < output_count; ++i) {
        std::memset(outputs[i].data, 0, outputs[i].numberOfChannels * outputs[i].samplesPerChannel * sizeof(float));
      }
      if (!input_count || !inputs[0].numberOfChannels || !d.open.load(std::memory_order_acquire)) {
        return true;
      }
      const auto& in = inputs[0];
      std::uint32_t frames = in.samplesPerChannel, at = d.written.load(std::memory_order_relaxed);
      if (ring_frames - (at - d.read.load(std::memory_order_acquire)) < frames) {
        d.skipped.fetch_add(1, std::memory_order_relaxed);
        return true;
      }
      const float* left = in.data;
      const float* right = in.numberOfChannels > 1 ? in.data + frames : in.data;
      for (std::uint32_t i = 0; i < frames; ++i) {
        float* to = d.ring + ((at + i) % ring_frames) * channels;
        to[0] = left[i];
        to[1] = right[i];
      }
      d.written.store(at + frames, std::memory_order_release);
      recorded.fetch_add(frames, std::memory_order_relaxed);
      if (at + frames - d.read.load(std::memory_order_relaxed) >= period) {
        wake();
      }
      return true;
    }
    auto& out = outputs[0];
    std::uint32_t frames = out.samplesPerChannel, count = 0;
    if (d.open.load(std::memory_order_acquire)) {
      std::uint32_t at = d.read.load(std::memory_order_relaxed);
      std::uint32_t ready = d.written.load(std::memory_order_acquire) - at;
      count = std::min(frames, ready);
      for (std::uint32_t i = 0; i < count; ++i) {
        const float* from = d.ring + ((at + i) % ring_frames) * channels;
        for (int c = 0; c < out.numberOfChannels; ++c) {
          out.data[c * frames + i] = from[c % channels];
        }
      }
      d.read.store(at + count, std::memory_order_release);
      played.fetch_add(frames, std::memory_order_relaxed);
      missed.fetch_add(frames - count, std::memory_order_relaxed);
      if (ready - count <= keep_ahead(d, frames, frames - count) - period) {
        wake();
      }
    }
    // it comes back and ends over about a millisecond, a hard cut clicks
    if (count && !d.sounding) {
      for (std::uint32_t i = 0; i < std::min(count, fade_frames); ++i) {
        for (int c = 0; c < out.numberOfChannels; ++c) {
          out.data[c * frames + i] *= (float)i / fade_frames;
        }
      }
    }
    for (int c = 0; c < out.numberOfChannels; ++c) {
      float from = count ? out.data[c * frames + count - 1] : d.last[c % channels];
      for (std::uint32_t i = count; i < frames; ++i) {
        std::uint32_t past = i - count;
        out.data[c * frames + i] = past < fade_frames ? from * (1.f - (float)(past + 1) / fade_frames) : 0.f;
      }
      d.last[c % channels] = out.data[(c + 1) * frames - 1];
    }
    d.sounding = count == frames;
    return true;
  }

  // the devices' thread: sleeps until the audio thread took or brought a period
  static void run() {
    float block[period * channels];
    for (;;) {
      std::uint32_t seen = signal.load(std::memory_order_acquire);
      {
        std::lock_guard<std::mutex> guard(lock);
        for (auto& d : devices) {
          if (!d.open.load(std::memory_order_acquire)) {
            continue;
          }
          if (d.microphone) {
            std::uint32_t at = d.read.load(std::memory_order_relaxed);
            for (; d.written.load(std::memory_order_acquire) - at >= period; at += period) {
              for (std::uint32_t i = 0; i < period; ++i) {
                std::memcpy(block + i * channels, d.ring + ((at + i) % ring_frames) * channels, channels * sizeof(float));
              }
              d.read.store(at + period, std::memory_order_release);
              d.record(d.user, block, period);
              d.served.store(emscripten_get_now(), std::memory_order_relaxed);
            }
            continue;
          }
          std::uint32_t at = d.written.load(std::memory_order_relaxed);
          for (; at - d.read.load(std::memory_order_acquire) <= d.ahead.load(std::memory_order_relaxed) - period; at += period) {
            d.play(d.user, block, period);
            d.served.store(emscripten_get_now(), std::memory_order_relaxed);
            for (std::uint32_t i = 0; i < period; ++i) {
              std::memcpy(d.ring + ((at + i) % ring_frames) * channels, block + i * channels, channels * sizeof(float));
            }
            d.written.store(at + period, std::memory_order_release);
          }
        }
      }
      emscripten_futex_wait(&signal, seen, 1000);
    }
  }

  // The page has one output for everything it plays. The one somebody picked stays while its device is open, also when
  // another opens that doesn't care and says ""
  static void pick_sink() {
    const char* id = default_output.c_str();
    for (auto& d : devices) {
      if (d.used && !d.microphone && !d.id.empty()) {
        id = d.id.c_str();
      }
    }
    fan_web_js_audio_sink(context, id);
  }

  // the browser's side of a device, once its audio thread is up
  static void attach(device_t& d) {
    if (!worklet_ready || !d.used) {
      return;
    }
    if (!d.has_node) {
      int output_channels[1] = {(int)channels};
      EmscriptenAudioWorkletNodeCreateOptions options = {.numberOfInputs = d.microphone ? 1 : 0, .numberOfOutputs = 1, .outputChannelCounts = output_channels};
      d.node = emscripten_create_wasm_audio_worklet_node(context, "fan", &options, process, &d);
      emscripten_audio_node_connect(d.node, context, 0, 0);
      d.has_node = true;
    }
    if (d.shared) {
      fan_web_js_shared_open(context, d.node, d.slot, d.generation);
    }
    else if (d.microphone) {
      fan_web_js_mic_open(context, d.node, d.slot, d.generation, d.id.c_str());
    }
    else {
      pick_sink();
    }
  }

  static bool start_audio() {
    if (context) {
      return true;
    }
    EmscriptenWebAudioCreateAttributes attributes = {.latencyHint = "interactive", .sampleRate = 48000};
    context = emscripten_create_audio_context(&attributes);
    if (!context) {
      return false;
    }
    fan_web_js_audio_unlock(context);
    fan_web_js_mic_slow();
    std::free(fan_web_js_audio_device(false, 0, 0)); // the browser answers later: the list is there when it is asked for
    std::thread(run).detach();
    emscripten_start_wasm_audio_worklet_thread_async(context, worklet_stack, sizeof(worklet_stack), [](EMSCRIPTEN_WEBAUDIO_T context, bool ok, void*) {
      if (!ok) {
        return;
      }
      WebAudioWorkletProcessorCreateOptions options = {.name = "fan"};
      emscripten_create_wasm_audio_worklet_processor_async(context, &options, [](EMSCRIPTEN_WEBAUDIO_T, bool ok, void*) {
        worklet_ready = ok;
        for (auto& d : devices) {
          attach(d);
        }
      }, nullptr);
    }, nullptr);
    return true;
  }

  static device_t* open_here(bool microphone, play_t play, record_t record, failed_t failed, void* user, const char* id, bool shared) {
    if (!start_audio()) {
      return nullptr;
    }
    device_t* d = nullptr;
    // a device keeps its node, which is made for one direction
    for (auto& other : devices) {
      if (!other.used && (!other.has_node || other.microphone == microphone)) {
        d = &other;
        if (other.has_node) {
          break;
        }
      }
    }
    if (!d) {
      return nullptr;
    }
    {
      std::lock_guard<std::mutex> guard(lock);
      d->slot = (int)(d - devices);
      d->microphone = microphone;
      d->shared = shared;
      d->used = true;
      ++d->generation;
      d->id = id ? id : "";
      d->play = play;
      d->record = record;
      d->failed = failed;
      d->user = user;
      // what is left from the use before
      d->read.store(d->written.load());
      d->first = d->written.load();
      d->open.store(true, std::memory_order_release);
    }
    wake();
    fan_web_js_audio_note(shared ? "shared sound opened" : microphone ? "microphone asked for" : "an output opened");
    attach(*d);
    return d;
  }

  static device_t* open(bool microphone, play_t play, record_t record, failed_t failed, void* user, const char* id, bool shared = false) {
    return on_page([&] { return open_here(microphone, play, record, failed, user, id, shared); });
  }

  device_t* open_output(play_t play, void* user, const char* device_id) {
    return open(false, play, nullptr, nullptr, user, device_id);
  }
  device_t* open_microphone(record_t record, failed_t failed, void* user, const char* device_id) {
    return open(true, nullptr, record, failed, user, device_id);
  }
  device_t* open_shared_screen(record_t record, void* user) {
    return open(true, nullptr, record, nullptr, user, "", true);
  }
  void close(device_t* d) {
    on_page([&] {
      if (d->microphone) {
        fan_web_js_mic_close(d->slot);
      }
      {
        std::lock_guard<std::mutex> guard(lock);
        d->open.store(false, std::memory_order_release);
        d->used = false;
      }
      fan_web_js_audio_note(d->shared ? "shared sound closed" : d->microphone ? "microphone closed" : "an output closed");
      if (!d->microphone && worklet_ready) {
        pick_sink();
      }
      return true;
    });
  }

  void list(bool microphones, void* user, void (*add)(void*, const char*, const char*)) {
    for (int i = 0;; ++i) {
      char* id = on_page([&] { return fan_web_js_audio_device(microphones, i, 0); });
      if (!id) {
        return;
      }
      char* name = on_page([&] { return fan_web_js_audio_device(microphones, i, 1); });
      add(user, id, name ? name : "");
      std::free(name);
      std::free(id);
    }
  }

  std::uint32_t list_version() {
    return (std::uint32_t)on_page([] { return fan_web_js_devices_version(); });
  }

  void set_default_output(const char* device_id) {
    on_page([&] {
      default_output = device_id;
      if (context) {
        pick_sink();
      }
      return true;
    });
  }

  stats_t stats() {
    return {played.load(), missed.load(), recorded.load()};
  }

  char* debug() {
    return on_page([] {
      std::string s;
      char line[200];
      double now = emscripten_get_now();
      for (auto& d : devices) {
        if (!d.used) {
          continue;
        }
        double served = d.served.load(std::memory_order_relaxed);
        std::snprintf(line, sizeof(line), "%s %d\t%.1f s %s, %u of %u frames waiting, %u blocks lost, last %s\n",
          d.shared ? "Shared sound" : d.microphone ? "Microphone" : "Output", d.slot, (d.microphone ? d.written.load() : d.read.load()) / 48000.0,
          d.microphone ? "recorded" : "played", d.written.load() - d.read.load(), d.microphone ? period : d.ahead.load(), d.skipped.load(),
          served ? (std::to_string((int)(now - served)) + " ms ago").c_str() : "never");
        s += line;
      }
      std::snprintf(line, sizeof(line), "Sound not ready in time\t%.1f s of %.1f s\n", missed.load() / 48000.0, played.load() / 48000.0);
      s += line;
      char* browser = fan_web_js_audio_debug(context);
      s += browser;
      std::free(browser);
      return strdup(s.c_str());
    });
  }
}

extern "C" EMSCRIPTEN_KEEPALIVE void fan_web_mic_failed(int slot, int generation, const char* reason) {
  auto& d = fan::web_audio::devices[slot];
  if (d.used && d.generation == generation && d.failed) {
    d.failed(d.user, reason);
  }
}

// from fan_web_js_mic_slow, 48 kHz stereo. The audio thread writes nothing then, no source is connected to its node
extern "C" EMSCRIPTEN_KEEPALIVE void fan_web_mic_samples(int slot, int generation, const float* samples, int frames) {
  using namespace fan::web_audio;
  auto& d = devices[slot];
  if (!d.used || !d.microphone || d.generation != generation) {
    return;
  }
  std::uint32_t at = d.written.load(std::memory_order_relaxed);
  if (ring_frames - (at - d.read.load(std::memory_order_acquire)) < (std::uint32_t)frames) {
    d.skipped.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  for (int i = 0; i < frames; ++i) {
    std::memcpy(d.ring + ((at + i) % ring_frames) * channels, samples + i * channels, channels * sizeof(float));
  }
  d.written.store(at + frames, std::memory_order_release);
  recorded.fetch_add(frames, std::memory_order_relaxed);
  wake();
}

#else

namespace fan::web_audio {
  device_t* open_output(play_t, void*, const char*) { return nullptr; }
  device_t* open_microphone(record_t, failed_t, void*, const char*) { return nullptr; }
  device_t* open_shared_screen(record_t, void*) { return nullptr; }
  void close(device_t*) {}
  std::uint32_t list_version() { return 0; }
  void set_default_output(const char*) {}
  void list(bool, void*, void (*)(void*, const char*, const char*)) {}
  stats_t stats() { return {}; }
  char* debug() { return nullptr; }
}

#endif
#endif

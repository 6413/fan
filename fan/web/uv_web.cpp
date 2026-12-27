// libuv for the browser: the part of it that fan.event and fan.network use, so both are the same code on the web.
// A tcp connection and a udp socket are each a WebSocket to fan's relay (fan.network.web_relay) at the page's own
// address, which passes them on to its server. The ip and port asked for only name the peer, a page can't pick them.
// Nothing here polls: the browser calls in with a message, and one browser timer wakes for the next thing due.
// Where main has a thread of its own (web/build.py --engine) the loop is that thread's: uv_run waits there as it does on
// the desktop, the page's thread only passes on what the sockets bring and what goes out
#if defined(FAN_WEB)

#include <uv.h>
#include <emscripten.h>
#include <emscripten/threading.h>
#include <emscripten/eventloop.h>
#include <emscripten/html5.h>
#include <emscripten/websocket.h>
#if defined(__EMSCRIPTEN_PTHREADS__)
  #include <emscripten/proxying.h>
#endif

#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

EM_JS(char*, fan_web_js_relay, (), {
  return stringToNewUTF8((location.protocol == 'https:' ? 'wss://' : 'ws://') + location.host + '/fan');
});

// what went wrong with the page's drawing (web/shell.html keeps it): "name\tvalue\n" lines
EM_JS(char*, fan_web_js_page_debug, (), {
  let text = 'Graphics errors\t' + (Module['fanGpuErrors'] ? Module['fanGpuErrors'] + ', last ' + Module['fanGpuError'].replace(/\s+/g, ' ') : 'none') + '\n';
  if (Module['fanShare'] && performance.now() - Module['fanShare'].at < 5000) {
    text += 'Own share\t' + Module['fanShare'].text + '\n';
  }
  text += 'Errors gone past\t' + (Module['fanThrew'] ? Module['fanThrew'] + ', last in ' + Module['fanThrewLast'].replace(/\s+/g, ' ') : 'none') + '\n';
  try {
    for (const l of JSON.parse(sessionStorage.fanStopped || '[]')) {
      text += 'Page stood still\t' + Math.round((Date.now() - l.at) / 1000) + ' s ago: ' + l.why.replace(/\s+/g, ' ').slice(0, 300) + '\n';
    }
    for (const l of JSON.parse(sessionStorage.fanLost || '[]').slice(-3)) {
      text += 'Graphics card lost\t' + Math.round((Date.now() - l.at) / 1000) + ' s ago: ' + l.why.replace(/\s+/g, ' ').slice(0, 200) + '\n';
    }
  } catch {}
  return stringToNewUTF8(text);
});

// Datagrams over WebRTC, which is udp: a lost one does not hold up those after it. On the page's thread. The relay
// answers through the WebSocket, and it is the only one asked: no other server is in it
EM_JS(void, fan_web_js_rtc_open, (void* id), {
  if (typeof RTCPeerConnection == 'undefined') return;
  const all = globalThis.fanRtc ??= new Map();
  const pc = new RTCPeerConnection();
  const channel = pc.createDataChannel('fan', { ordered: false, maxRetransmits: 0 });
  const own = { pc, channel };
  all.set(id, own);
  const live = () => all.get(id) === own;
  const lost = () => { if (live()) _fan_web_rtc_lost(id); };
  channel.binaryType = 'arraybuffer';
  channel.onopen = () => { if (live()) _fan_web_rtc_opened(id); };
  channel.onclose = lost;
  // the program holds its large packets back while much waits: it has to hear when that went out
  channel.bufferedAmountLowThreshold = 24 * 1024;
  channel.onbufferedamountlow = () => { if (live()) _fan_web_rtc_drained(id); };
  channel.onmessage = e => {
    if (!live()) return;
    const text = typeof e.data == 'string';
    const data = text ? new TextEncoder().encode(e.data) : new Uint8Array(e.data);
    const memory = _fan_web_rtc_room(data.length);
    HEAPU8.set(data, memory);
    _fan_web_rtc_message(id, data.length, text);
  };
  pc.onconnectionstatechange = () => {
    if (pc.connectionState == 'failed' || pc.connectionState == 'disconnected') lost();
  };
  (async () => {
    await pc.setLocalDescription(await pc.createOffer());
    if (pc.iceGatheringState != 'complete') {
      await new Promise(done => {
        pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState == 'complete') done(); });
        setTimeout(done, 1000);
      });
    }
    if (!live()) return;
    const offer = stringToNewUTF8('fan: offer\n' + pc.localDescription.sdp);
    _fan_web_rtc_offer(id, offer);
    _free(offer);
  })().catch(lost);
});
EM_JS(void, fan_web_js_rtc_answer, (void* id, const char* sdp), {
  const own = globalThis.fanRtc?.get(id);
  own?.pc.setRemoteDescription({ type: 'answer', sdp: UTF8ToString(sdp) }).catch(() => {
    if (globalThis.fanRtc.get(id) === own) _fan_web_rtc_lost(id);
  });
});
EM_JS(void, fan_web_js_rtc_close, (void* id), {
  const own = globalThis.fanRtc?.get(id);
  globalThis.fanRtc?.delete(id);
  own?.pc.close();
});
EM_JS(int, fan_web_js_rtc_send, (void* id, const char* data, int size, int text), {
  const channel = globalThis.fanRtc?.get(id)?.channel;
  if (channel?.readyState != 'open') return 0;
  try { channel.send(text ? UTF8ToString(data, size) : HEAPU8.slice(data, data + size)); } catch { return 0; }
  return 1;
});
EM_JS(int, fan_web_js_rtc_waiting, (void* id), {
  return globalThis.fanRtc?.get(id)?.channel.bufferedAmount ?? 0;
});

// made before any other file's globals: a program may have a socket or a timer among its own, libuv lets it
#define FAN_FIRST __attribute__((init_priority(101)))

namespace {
  constexpr unsigned active = 1, closing = 2, closed = 4;
  // a write reports done once the browser has at most this much waiting to go out
  constexpr std::size_t write_low = 1 << 20;
  // more waiting than this and datagrams are dropped, as a full socket buffer would
  constexpr std::size_t datagram_backlog = 1 << 20;
  // Large ones are dropped long before that: they are what fills it, video for one. Small ones, a voice or a ping, still
  // go. All of them were dropped alike, and a voice was gone while its speaker shared a screen
  constexpr std::size_t datagram_backlog_large = 256 * 1024;
  constexpr std::size_t datagram_small = 700;
  constexpr std::size_t datagram_queue = 4096;
  constexpr std::size_t write_chunk = 256 * 1024;

  std::string relay FAN_FIRST;

  // the browser's side of a socket, on the page's thread
  struct socket_t : std::enable_shared_from_this<socket_t> {
    EMSCRIPTEN_WEBSOCKET_T ws = 0;
    bool looks_again = false; // measure
    int id = 0;
    std::string url;
    std::atomic<std::size_t> waiting {0}; // bytes not out yet
    bool answers = false; // the relay said it answers probes
    std::uint64_t received = 0, told = 0; // bytes of datagrams, and how many the relay knows of
    double told_at = 0;
    // WebRTC beside it, where the relay has that: the datagrams go there once it is open
    bool rtc = false, rtc_open = false, rtc_offered = false;
    double rtc_retry = 0;
    int rtc_failed = 0;
    std::uint64_t rtc_got = 0; // datagrams that came by it
  };
  using socket_ptr_t = std::shared_ptr<socket_t>;
  enum class event_e { opened, message, closed, async };
  struct event_t {
    event_e type;
    int id = 0;
    socket_t* socket = nullptr;
    std::string data;
    bool clean = false;
    uv_async_t* async = nullptr;
    double at = 0; // when the page's thread got it
  };

  // ---- where the datagrams wait on their way, for fan::network::connection_debug ----
  // the largest value of each second, and of the last half minute
  struct meter_t {
    double current = 0, last = 0;
    double seconds[30] = {};
    int at = 0;
    void add(double v) { current = std::max(current, v); }
    void roll() {
      last = std::exchange(current, 0);
      seconds[at++ % 30] = last;
    }
    double worst() const { return *std::max_element(std::begin(seconds), std::end(seconds)); }
  };
  struct link_t {
    std::mutex mutex;
    meter_t silence;   // the longest time without a datagram
    meter_t page;      // how late the page's thread gets to its work
    meter_t handover;  // from the page's thread to the program's loop
    meter_t unread;    // datagrams the program has not taken yet
    meter_t unsent;    // KB the browser has not sent yet
    meter_t video;     // round trip through the datagrams' connection, behind whatever waits in it
    meter_t other;     // the same through the other connection: the network alone
    std::uint64_t count = 0, bytes = 0, dropped_in = 0, dropped_out = 0, reconnects = 0;
    double rate = 0, kbps = 0;
    double last_datagram = 0;
    bool rtc = false; // the datagrams go over WebRTC
    // what the relay said of its side
    double relay_queue = 0, relay_peak = 0, relay_kernel = 0, relay_kbps = 0;
    std::uint64_t relay_dropped = 0;
    bool relay_told = false;
    std::uint64_t way_sent = 0, way_lost = 0; // datagrams of the WebRTC connection, from the server to here
    std::string page_lines; // of fan_web_js_page_debug, which only the page's thread can ask
    // the page's thread only
    std::vector<socket_t*> sockets;
    double tick = 0, second = 0;
    std::uint64_t second_count = 0, second_bytes = 0;
    int probe = 0;
    bool ticking = false;
  };
  link_t link_debug FAN_FIRST;

  struct net_t {
    uv_handle_t* handle = nullptr;
    int id = 0;
    socket_ptr_t ws;
    bool open = false;
    bool reading = false;
    int ended = 0; // UV_EOF or an error, told to the reader after what came before it
    uv_connect_t* connect = nullptr;
    uv_alloc_cb alloc = nullptr;
    uv_read_cb read = nullptr;
    uv_udp_recv_cb recv = nullptr;
    std::deque<std::string> in;
    std::size_t in_at = 0;
    std::vector<std::string> out; // datagrams sent before the socket was open
    sockaddr_storage peer {};
    double retry_at = 0;
  };
  struct job_t {
    void* req;
    std::function<void()> run;
  };
  struct write_t {
    uv_write_t* req;
    int id;
  };

  std::unordered_map<uv_handle_t*, net_t*> nets FAN_FIRST;
  std::unordered_map<int, net_t*> nets_by_id FAN_FIRST;
  int next_id = 1;

  std::unordered_set<uv_handle_t*> handles FAN_FIRST;
  std::vector<uv_timer_t*> timers;
  std::vector<uv_idle_t*> idles;
  std::vector<uv_async_t*> asyncs;
  std::deque<job_t> jobs FAN_FIRST;
  std::vector<write_t> writes;
  std::uint64_t timer_order = 0;

  bool pumping = false;
  int wake = 0;
  double wake_at = 0;

  uv_handle_t* base(auto* h) {
    return reinterpret_cast<uv_handle_t*>(h);
  }
  double now_ms() {
    return emscripten_get_now();
  }

  void pump();
  void handle_event(event_t& e);

  // on the page's thread, 20 times a second: how late it comes tells how busy that thread is. Once a second the relay
  // is asked through each connection, its answer waits behind everything else on the way
  void link_tick(void*) {
    auto& l = link_debug;
    double now = now_ms();
    std::lock_guard<std::mutex> guard(l.mutex);
    if (l.tick) {
      l.page.add(std::max(0.0, now - l.tick - 50));
    }
    l.tick = now;
    if (now - l.second < 1000) {
      return;
    }
    double passed = l.second ? (now - l.second) / 1000 : 1;
    l.rate = (l.count - l.second_count) / passed;
    l.kbps = (l.bytes - l.second_bytes) * 8 / 1000.0 / passed;
    l.second = now;
    l.second_count = l.count;
    l.second_bytes = l.bytes;
    for (auto* m : {&l.silence, &l.page, &l.handover, &l.unread, &l.unsent, &l.video, &l.other}) {
      m->roll();
    }
    if (char* page = fan_web_js_page_debug()) {
      l.page_lines = page;
      std::free(page);
    }
    ++l.probe;
    for (auto* s : l.sockets) {
      if (!s->ws || !s->answers) {
        continue;
      }
      // the page's numbers go along, the relay writes them in the server's log when something is slow
      char text[400];
      std::snprintf(text, sizeof(text), "fan? %.1f trip %.0f other %.0f silence %.0f page %.0f handover %.0f unread %.0f lost_in %llu "
        "unsent %.0f lost_out %llu rate %.0f kbps %.0f", now, l.video.last, l.other.last, l.silence.last, l.page.last,
        l.handover.last, l.unread.last, (unsigned long long)l.dropped_in, l.unsent.last, (unsigned long long)l.dropped_out,
        l.rate, l.kbps);
      if (!s->rtc_open || !fan_web_js_rtc_send(s, text, (int)std::strlen(text), 1)) {
        emscripten_websocket_send_utf8_text(s->ws, text);
      }
      if (s->rtc && !s->rtc_offered && now >= s->rtc_retry) {
        s->rtc_offered = true;
        fan_web_js_rtc_open(s);
      }
    }
  }
  // the relay's own words, on the page's thread
  void link_answer(socket_t& s, const char* text) {
    if (std::strncmp(text, "fan: answer\n", 12) == 0) {
      fan_web_js_rtc_answer(&s, text + 12);
      return;
    }
    if (std::strncmp(text, "fan!", 4) != 0) {
      return;
    }
    if (std::strcmp(text, "fan! rtc") == 0) {
      s.rtc = s.rtc_offered = true;
      fan_web_js_rtc_open(&s);
    }
    s.answers = true;
    auto& l = link_debug;
    double sent = 0, queue = 0, peak = 0, kernel = 0, kbps = 0;
    unsigned long long dropped = 0, count = 0;
    int told = std::sscanf(text, "fan! %lf %lf %lf %lf %llu %lf %llu", &sent, &queue, &peak, &kernel, &dropped, &kbps, &count);
    if (told < 6) {
      return; // its first word: it answers
    }
    bool datagrams = s.url.ends_with("/udp");
    std::lock_guard<std::mutex> guard(l.mutex);
    (datagrams ? l.video : l.other).add(now_ms() - sent);
    if (datagrams) {
      l.relay_queue = queue;
      l.relay_peak = peak;
      l.relay_kernel = kernel;
      l.relay_dropped = dropped;
      l.relay_kbps = kbps;
      l.relay_told = true;
      if (told == 7) {
        l.way_sent = count;
        l.way_lost = count > s.rtc_got ? count - s.rtc_got : 0;
      }
    }
  }

#if defined(__EMSCRIPTEN_PTHREADS__)
  std::mutex event_mutex;
  std::vector<event_t> events;
  std::atomic<std::uint32_t> loop_signal {0};
  std::atomic<bool> stopping {false};

  void wake_loop() {
    loop_signal.fetch_add(1, std::memory_order_release);
    emscripten_futex_wake(&loop_signal, 1);
  }
  // main has a thread of its own
  constexpr bool threaded() {
  #if defined(FAN_WEB_ENGINE)
    return true;
  #else
    return false;
  #endif
  }

  struct outgoing_t {
    socket_ptr_t socket;
    std::string data;
    bool close = false;
  };
  std::mutex out_mutex;
  std::vector<outgoing_t> outgoing;
#else
  constexpr bool threaded() {
    return false;
  }
#endif

  // datagrams of this side, by the way they went
  std::atomic<std::uint64_t> sent_rtc {0}, sent_ws {0}, sent_nowhere {0};

  void send_now(socket_t& s, const std::string& data) {
    if (s.rtc_open && fan_web_js_rtc_send(&s, data.data(), (int)data.size(), 0)) {
      ++sent_rtc;
      return;
    }
    if (s.ws) {
      emscripten_websocket_send_binary(s.ws, (void*)data.data(), data.size());
      if (s.url.ends_with("/udp")) {
        ++sent_ws;
      }
    }
    else {
      ++sent_nowhere;
    }
  }
  void close_now(socket_t& s) {
    std::erase(link_debug.sockets, &s);
    if (s.ws) {
      if (s.rtc) {
        fan_web_js_rtc_close(&s);
        if (std::exchange(s.rtc_open, false)) {
          std::lock_guard<std::mutex> guard(link_debug.mutex);
          link_debug.rtc = false;
        }
      }
      emscripten_websocket_close(s.ws, 1000, nullptr);
      emscripten_websocket_delete(s.ws);
      s.ws = 0;
    }
  }
  void measure(socket_t& s) {
    std::size_t waiting = 0;
    if (s.ws) {
      emscripten_websocket_get_buffered_amount(s.ws, &waiting);
      if (s.rtc_open) {
        waiting += (std::size_t)fan_web_js_rtc_waiting(&s);
      }
    }
    s.waiting.store(waiting, std::memory_order_relaxed);
    if (waiting) {
      std::lock_guard<std::mutex> guard(link_debug.mutex);
      link_debug.unsent.add(waiting / 1024.0);
    }
    // A WebSocket doesn't say when it went out, WebRTC does (fan_web_rtc_drained). Who waits for it sends nothing that
    // would measure it again
    if (waiting && !s.rtc_open && !s.looks_again) {
      s.looks_again = true;
      emscripten_set_timeout([](void* p) {
        std::unique_ptr<std::weak_ptr<socket_t>> socket((std::weak_ptr<socket_t>*)p);
        if (auto s = socket->lock()) {
          s->looks_again = false;
          measure(*s);
        }
      }, 5, new std::weak_ptr<socket_t>(s.weak_from_this()));
    }
  }

  void to_socket(const socket_ptr_t& s, std::string data, bool close = false) {
  #if defined(__EMSCRIPTEN_PTHREADS__)
    if (!emscripten_is_main_runtime_thread()) {
      s->waiting.fetch_add(data.size(), std::memory_order_relaxed);
      bool first;
      {
        std::lock_guard<std::mutex> guard(out_mutex);
        first = outgoing.empty();
        outgoing.push_back({s, std::move(data), close});
      }
      // one call over to the page for all that gathers until it gets to it
      if (first) {
        emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), [](void*) {
          std::vector<outgoing_t> all;
          {
            std::lock_guard<std::mutex> guard(out_mutex);
            all.swap(outgoing);
          }
          for (auto& o : all) {
            o.close ? close_now(*o.socket) : send_now(*o.socket, o.data);
          }
          for (auto& o : all) {
            measure(*o.socket);
          }
        }, nullptr);
      }
      return;
    }
  #endif
    if (close) {
      close_now(*s);
    }
    else {
      send_now(*s, data);
      measure(*s);
    }
  }

  // what a socket brought, on the page's thread: to the loop
  void to_loop(event_t e) {
  #if defined(__EMSCRIPTEN_PTHREADS__)
    if (threaded()) {
      {
        std::lock_guard<std::mutex> guard(event_mutex);
        events.push_back(std::move(e));
      }
      wake_loop();
      return;
    }
  #endif
    handle_event(e);
    // a tab in the background gets its timers late: what is due goes along with the messages
    pump();
  }

  void schedule(double delay) {
    if (threaded()) {
      return; // uv_run looks for itself how long to wait
    }
    double at = now_ms() + std::max(delay, 0.0);
    if (wake) {
      if (wake_at <= at) {
        return;
      }
      emscripten_clear_timeout(wake);
    }
    wake_at = at;
    wake = emscripten_set_timeout([](void*) {
      wake = 0;
      pump();
    }, std::max(delay, 0.0), nullptr);
  }
  void schedule_next() {
    if (!jobs.empty() || !idles.empty() || !asyncs.empty()) {
      schedule(0);
      return;
    }
    if (!writes.empty()) {
      schedule(5);
    }
    double due = -1;
    for (auto* t : timers) {
      due = due < 0 ? (double)t->timeout : std::min(due, (double)t->timeout);
    }
    if (due >= 0) {
      schedule(due - now_ms());
    }
  }
  void later(void* req, std::function<void()> run) {
    jobs.push_back({req, std::move(run)});
    if (!pumping) {
      schedule(0);
    }
  }

  std::size_t backlog(net_t& n) {
    if (!n.ws) {
      return 0;
    }
    if (emscripten_is_main_runtime_thread()) {
      measure(*n.ws);
    }
    return n.ws->waiting.load(std::memory_order_relaxed);
  }

  void pump() {
    if (pumping) {
      return;
    }
    pumping = true;
    double now = now_ms();
    // the timers due now, in order. One started by them waits for the next pass
    std::vector<uv_timer_t*> due;
    for (auto* t : timers) {
      if ((double)t->timeout <= now) {
        due.push_back(t);
      }
    }
    std::sort(due.begin(), due.end(), [](auto* a, auto* b) {
      return a->timeout != b->timeout ? a->timeout < b->timeout : a->start_id < b->start_id;
    });
    for (auto* t : due) {
      // stopped, or gone, by one before it
      if (std::find(timers.begin(), timers.end(), t) == timers.end() || (double)t->timeout > now) {
        continue;
      }
      uv_timer_cb cb = t->timer_cb;
      if (t->repeat) {
        t->timeout = (std::uint64_t)now + t->repeat;
      }
      else {
        uv_timer_stop(t);
      }
      cb(t);
    }
    if (!writes.empty()) {
      auto waiting = std::move(writes);
      writes.clear();
      for (auto& w : waiting) {
        auto n = nets_by_id.find(w.id);
        if (n != nets_by_id.end() && n->second->open && backlog(*n->second) > write_low) {
          writes.push_back(w);
          continue;
        }
        w.req->cb(w.req, n == nets_by_id.end() ? UV_ECANCELED : n->second->open ? 0 : UV_ECONNRESET);
      }
    }
    for (std::size_t count = jobs.size(); count && !jobs.empty(); --count) {
      auto job = std::move(jobs.front());
      jobs.pop_front();
      job.run();
    }
    for (auto* a : std::exchange(asyncs, {})) {
      if (handles.contains(base(a))) {
        a->async_cb(a);
      }
    }
    for (auto* i : std::vector<uv_idle_t*>(idles)) {
      if (std::find(idles.begin(), idles.end(), i) != idles.end()) {
        i->idle_cb(i);
      }
    }
    pumping = false;
    schedule_next();
  }

  void init(uv_loop_t* loop, auto* h, uv_handle_type type) {
    h->loop = loop;
    h->type = type;
    h->flags = 0;
    h->close_cb = nullptr;
    handles.insert(base(h));
  }
  net_t* net_of(const void* h) {
    auto n = nets.find((uv_handle_t*)h);
    return n == nets.end() ? nullptr : n->second;
  }
  net_t* net_new(uv_handle_t* h) {
    auto* n = new net_t;
    n->handle = h;
    n->id = next_id++;
    nets[h] = n;
    nets_by_id[n->id] = n;
    return n;
  }

  // what came in, to whoever reads. The callback may stop reading or close the handle
  void deliver(int id) {
    for (;;) {
      auto found = nets_by_id.find(id);
      if (found == nets_by_id.end() || !found->second->reading) {
        return;
      }
      net_t& n = *found->second;
      if (n.in.empty()) {
        if (n.ended && n.read) {
          n.reading = false;
          uv_buf_t none = uv_buf_init(nullptr, 0);
          n.read((uv_stream_t*)n.handle, n.ended, &none);
        }
        return;
      }
      uv_buf_t buf = uv_buf_init(nullptr, 0);
      n.alloc(n.handle, 65536, &buf);
      if (!buf.base || !buf.len) {
        return;
      }
      const std::string& front = n.in.front();
      std::size_t size = std::min(buf.len, front.size() - n.in_at);
      std::memcpy(buf.base, front.data() + n.in_at, size);
      n.in_at += size;
      if (n.recv || n.in_at == front.size()) {
        n.in.pop_front();
        n.in_at = 0;
      }
      if (n.recv) {
        n.recv((uv_udp_t*)n.handle, (ssize_t)size, &buf, (const sockaddr*)&n.peer, 0);
      }
      else {
        n.read((uv_stream_t*)n.handle, (ssize_t)size, &buf);
      }
    }
  }

  void drop_socket(net_t& n) {
    if (n.ws) {
      to_socket(n.ws, {}, true);
      n.ws.reset();
    }
    n.open = false;
  }

  void ended(int id, int status) {
    auto found = nets_by_id.find(id);
    if (found == nets_by_id.end()) {
      return;
    }
    net_t& n = *found->second;
    drop_socket(n);
    if (n.handle->type == UV_UDP) {
      // a udp socket has no connection to lose: the next datagram opens another
      n.retry_at = now_ms() + 500;
      {
        std::lock_guard<std::mutex> guard(link_debug.mutex);
        ++link_debug.reconnects;
      }
      return;
    }
    n.ended = status;
    if (auto* c = std::exchange(n.connect, nullptr)) {
      c->cb(c, status == UV_EOF ? UV_ECONNREFUSED : status);
      return;
    }
    deliver(id);
  }

  // a datagram that came, by either way. On the page's thread
  double count_datagram(std::size_t size) {
    double now = now_ms();
    auto& l = link_debug;
    std::lock_guard<std::mutex> guard(l.mutex);
    if (l.last_datagram) {
      l.silence.add(now - l.last_datagram);
    }
    l.last_datagram = now;
    ++l.count;
    l.bytes += size;
    return now;
  }

  // on the page's thread
  void connect_socket(void* p) {
    auto& s = *(socket_t*)p;
    if (relay.empty()) {
      char* own = fan_web_js_relay();
      relay = own;
      std::free(own);
    }
    s.url = relay + s.url;
    EmscriptenWebSocketCreateAttributes attributes;
    emscripten_websocket_init_create_attributes(&attributes);
    attributes.url = s.url.c_str();
    int ws = emscripten_websocket_new(&attributes);
    if (ws <= 0) {
      return;
    }
    s.ws = ws;
    link_debug.sockets.push_back(&s);
    if (!std::exchange(link_debug.ticking, true)) {
      emscripten_set_interval(link_tick, 50, nullptr);
    }
    // the socket is closed before its struct goes, no callback comes after that
    emscripten_websocket_set_onopen_callback(ws, &s, [](int, const EmscriptenWebSocketOpenEvent*, void* data) -> bool {
      auto& s = *(socket_t*)data;
      to_loop({.type = event_e::opened, .id = s.id, .socket = &s});
      return true;
    });
    emscripten_websocket_set_onmessage_callback(ws, &s, [](int, const EmscriptenWebSocketMessageEvent* e, void* data) -> bool {
      auto& s = *(socket_t*)data;
      if (e->isText) {
        link_answer(s, (const char*)e->data);
      }
      else if (e->numBytes) {
        double now = now_ms();
        if (s.url.ends_with("/udp")) {
          count_datagram(e->numBytes);
          // The relay sends only so much ahead of what is here: more would wait on the way, and all after it. Told with
          // the messages themselves, a timer comes once a second in a tab that is not seen
          s.received += e->numBytes;
          if (s.answers && (s.received - s.told >= 32 * 1024 || now - s.told_at >= 30)) {
            s.told = s.received;
            s.told_at = now;
            char text[40];
            std::snprintf(text, sizeof(text), "fan+ %llu", (unsigned long long)s.received);
            emscripten_websocket_send_utf8_text(s.ws, text);
          }
        }
        to_loop({.type = event_e::message, .id = s.id, .socket = &s, .data = std::string((const char*)e->data, e->numBytes), .at = now});
      }
      return true;
    });
    emscripten_websocket_set_onclose_callback(ws, &s, [](int, const EmscriptenWebSocketCloseEvent* e, void* data) -> bool {
      auto& s = *(socket_t*)data;
      to_loop({.type = event_e::closed, .id = s.id, .socket = &s, .clean = (bool)e->wasClean});
      return true;
    });
  }

  std::string rtc_room;

  bool open_socket(net_t& n, const char* path) {
    auto s = std::make_shared<socket_t>();
    s->id = n.id;
    s->url = path;
  #if defined(__EMSCRIPTEN_PTHREADS__)
    if (!emscripten_is_main_runtime_thread()) {
      emscripten_proxy_sync(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), connect_socket, s.get());
    }
    else
  #endif
    connect_socket(s.get());
    if (!s->ws) {
      return false;
    }
    n.ws = s;
    return true;
  }

  void handle_event(event_t& e) {
    if (e.type == event_e::async) {
      if (handles.contains(base(e.async))) {
        __atomic_store_n(&e.async->pending, 0, __ATOMIC_RELEASE);
        e.async->async_cb(e.async);
      }
      return;
    }
    auto found = nets_by_id.find(e.id);
    // a late event of a socket this handle had before is not for the one it has now
    if (found == nets_by_id.end() || found->second->ws.get() != e.socket) {
      return;
    }
    net_t& n = *found->second;
    if (e.type == event_e::opened) {
      n.open = true;
      for (auto& packet : std::exchange(n.out, {})) {
        to_socket(n.ws, std::move(packet));
      }
      if (auto* c = std::exchange(n.connect, nullptr)) {
        c->cb(c, 0);
      }
    }
    else if (e.type == event_e::message) {
      if (n.handle->type == UV_UDP) {
        std::lock_guard<std::mutex> guard(link_debug.mutex);
        link_debug.handover.add(now_ms() - e.at);
        link_debug.unread.add((double)n.in.size());
        if (n.in.size() >= datagram_queue) {
          ++link_debug.dropped_in;
          return;
        }
      }
      n.in.push_back(std::move(e.data));
      deliver(e.id);
    }
    else {
      ended(e.id, e.clean ? UV_EOF : UV_ECONNRESET);
    }
  }

  int unsupported() {
    return UV_ENOTSUP;
  }

  int file_done(uv_fs_t* req, uv_loop_t* loop, uv_fs_type type, uv_fs_cb cb, ssize_t result) {
    req->type = UV_FS;
    req->loop = loop;
    req->fs_type = type;
    req->cb = cb;
    req->ptr = nullptr;
    req->result = result < 0 ? -errno : result;
    if (cb) {
      later(req, [req, cb] { cb(req); });
      return 0;
    }
    return (int)req->result;
  }
  void fill_stat(uv_fs_t* req, const struct stat& s) {
    req->statbuf = {};
    req->statbuf.st_size = s.st_size;
    req->statbuf.st_mode = s.st_mode;
    req->statbuf.st_mtim.tv_sec = s.st_mtim.tv_sec;
    req->statbuf.st_mtim.tv_nsec = s.st_mtim.tv_nsec;
  }
  struct listing_t {
    std::vector<std::pair<std::string, uv_dirent_type_t>> entries;
    std::size_t next = 0;
  };
}

extern "C" {
  // another relay than the page's own: "wss://host/fan"
  void fan_web_set_relay(const char* address) {
    relay = address;
  }

  // ---- loop ----
  uv_loop_t* uv_default_loop() {
    static uv_loop_t loop {};
    return &loop;
  }
  int uv_loop_init(uv_loop_t* loop) {
    *loop = {};
    return 0;
  }
  int uv_loop_close(uv_loop_t*) {
    return 0;
  }
  int uv_run(uv_loop_t*, uv_run_mode mode) {
  #if defined(__EMSCRIPTEN_PTHREADS__)
    if (!emscripten_is_main_runtime_thread()) {
      stopping = false;
      while (!stopping) {
        std::uint32_t seen = loop_signal.load(std::memory_order_acquire);
        std::vector<event_t> came;
        {
          std::lock_guard<std::mutex> guard(event_mutex);
          came.swap(events);
        }
        for (auto& e : came) {
          handle_event(e);
        }
        pump();
        if (mode != UV_RUN_DEFAULT) {
          break;
        }
        double wait = -1;
        if (!jobs.empty() || !idles.empty()) {
          continue;
        }
        if (!writes.empty()) {
          // One that a callback just made is done with the next pass, only a full browser has to be waited for. Each of
          // several messages that wait for the one before took 5 ms
          wait = std::any_of(writes.begin(), writes.end(), [](auto& w) {
            auto n = nets_by_id.find(w.id);
            return n == nets_by_id.end() || !n->second->open || backlog(*n->second) <= write_low;
          }) ? 0 : 5;
        }
        for (auto* t : timers) {
          double left = std::max(0.0, (double)t->timeout - now_ms());
          wait = wait < 0 ? left : std::min(wait, left);
        }
        if (wait != 0) {
          emscripten_futex_wait(&loop_signal, seen, wait < 0 ? 1000 : wait);
        }
      }
      return 0;
    }
  #endif
    pump();
    if (mode == UV_RUN_DEFAULT) {
      // a page can't wait here: main ends, and the browser keeps calling in
      emscripten_exit_with_live_runtime();
    }
    return 1;
  }
  void uv_stop(uv_loop_t*) {
  #if defined(__EMSCRIPTEN_PTHREADS__)
    stopping = true;
    wake_loop();
  #endif
  }
  std::uint64_t uv_now(const uv_loop_t*) {
    return (std::uint64_t)now_ms();
  }
  void uv_update_time(uv_loop_t*) {}
  std::uint64_t uv_hrtime() {
    return (std::uint64_t)(now_ms() * 1e6);
  }
  void uv_sleep(unsigned int ms) {
    usleep(ms * 1000);
  }
  void uv_walk(uv_loop_t*, uv_walk_cb cb, void* arg) {
    for (auto* h : std::vector<uv_handle_t*>(handles.begin(), handles.end())) {
      cb(h, arg);
    }
  }

  // ---- handles ----
  int uv_is_closing(const uv_handle_t* h) {
    return (h->flags & (closing | closed)) != 0;
  }
  int uv_is_active(const uv_handle_t* h) {
    return (h->flags & active) != 0;
  }
  const char* uv_handle_type_name(uv_handle_type type) {
    switch (type) {
    #define name(upper, lower) case UV_##upper: return #lower;
      UV_HANDLE_TYPE_MAP(name)
    #undef name
      default: return nullptr;
    }
  }
  void uv_close(uv_handle_t* h, uv_close_cb cb) {
    std::erase(timers, (uv_timer_t*)h);
    std::erase(idles, (uv_idle_t*)h);
    std::erase(asyncs, (uv_async_t*)h);
    handles.erase(h);
    h->flags = closing;
    h->close_cb = cb;
    if (auto* n = net_of(h)) {
      auto* c = n->connect;
      drop_socket(*n);
      nets.erase(h);
      nets_by_id.erase(n->id);
      delete n;
      if (c) {
        later(c, [c] { c->cb(c, UV_ECANCELED); });
      }
    }
    later(nullptr, [h] {
      h->flags = closed;
      if (h->close_cb) {
        h->close_cb(h);
      }
    });
  }
  int uv_fileno(const uv_handle_t*, uv_os_fd_t*) {
    return UV_EBADF;
  }
  int uv_send_buffer_size(uv_handle_t*, int*) {
    return 0;
  }
  int uv_recv_buffer_size(uv_handle_t*, int*) {
    return 0;
  }
  int uv_cancel(uv_req_t* req) {
    auto job = std::find_if(jobs.begin(), jobs.end(), [&](auto& j) { return j.req == req; });
    if (job == jobs.end()) {
      return UV_EBUSY;
    }
    jobs.erase(job);
    if (req->type == UV_GETADDRINFO) {
      later(nullptr, [r = (uv_getaddrinfo_t*)req] { r->cb(r, UV_ECANCELED, nullptr); });
    }
    return 0;
  }

  // ---- timer, idle, async ----
  int uv_timer_init(uv_loop_t* loop, uv_timer_t* t) {
    init(loop, t, UV_TIMER);
    t->timer_cb = nullptr;
    t->timeout = t->repeat = 0;
    return 0;
  }
  int uv_timer_start(uv_timer_t* t, uv_timer_cb cb, std::uint64_t timeout, std::uint64_t repeat) {
    if (uv_is_closing(base(t)) || !cb) {
      return UV_EINVAL;
    }
    uv_timer_stop(t);
    t->timer_cb = cb;
    t->timeout = (std::uint64_t)std::ceil(now_ms()) + timeout;
    t->repeat = repeat;
    t->start_id = timer_order++;
    t->flags |= active;
    timers.push_back(t);
    if (!pumping) {
      schedule((double)timeout);
    }
    return 0;
  }
  int uv_timer_stop(uv_timer_t* t) {
    std::erase(timers, t);
    t->flags &= ~active;
    return 0;
  }
  int uv_timer_again(uv_timer_t* t) {
    if (!t->timer_cb) {
      return UV_EINVAL;
    }
    return t->repeat ? uv_timer_start(t, t->timer_cb, t->repeat, t->repeat) : 0;
  }
  void uv_timer_set_repeat(uv_timer_t* t, std::uint64_t repeat) {
    t->repeat = repeat;
  }
  std::uint64_t uv_timer_get_repeat(const uv_timer_t* t) {
    return t->repeat;
  }
  int uv_idle_init(uv_loop_t* loop, uv_idle_t* i) {
    init(loop, i, UV_IDLE);
    return 0;
  }
  int uv_idle_start(uv_idle_t* i, uv_idle_cb cb) {
    if (i->flags & active) {
      return 0;
    }
    i->idle_cb = cb;
    i->flags |= active;
    idles.push_back(i);
    if (!pumping) {
      schedule(0);
    }
    return 0;
  }
  int uv_idle_stop(uv_idle_t* i) {
    std::erase(idles, i);
    i->flags &= ~active;
    return 0;
  }
  int uv_async_init(uv_loop_t* loop, uv_async_t* a, uv_async_cb cb) {
    init(loop, a, UV_ASYNC);
    a->async_cb = cb;
    a->pending = 0;
    a->flags |= active;
    return 0;
  }
  int uv_async_send(uv_async_t* a) {
  #if defined(__EMSCRIPTEN_PTHREADS__)
    // the one call that any thread may make
    if (threaded() || !emscripten_is_main_runtime_thread()) {
      if (__atomic_exchange_n(&a->pending, 1, __ATOMIC_ACQ_REL)) {
        return 0;
      }
      if (threaded()) {
        to_loop({.type = event_e::async, .async = a});
        return 0;
      }
      emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), [](void* p) {
        to_loop({.type = event_e::async, .async = (uv_async_t*)p});
      }, a);
      return 0;
    }
  #endif
    if (std::find(asyncs.begin(), asyncs.end(), a) == asyncs.end()) {
      asyncs.push_back(a);
    }
    if (!pumping) {
      schedule(0);
    }
    return 0;
  }

  // ---- tcp ----
  int uv_tcp_init(uv_loop_t* loop, uv_tcp_t* t) {
    init(loop, t, UV_TCP);
    return 0;
  }
  int uv_tcp_connect(uv_connect_t* req, uv_tcp_t* t, const sockaddr*, uv_connect_cb cb) {
    if (net_of(t)) {
      return UV_EISCONN;
    }
    req->type = UV_CONNECT;
    req->handle = (uv_stream_t*)t;
    req->cb = cb;
    auto* n = net_new(base(t));
    n->connect = req;
    if (!open_socket(*n, "/tcp")) {
      nets.erase(base(t));
      nets_by_id.erase(n->id);
      delete n;
      return UV_ECONNREFUSED;
    }
    return 0;
  }
  int uv_tcp_bind(uv_tcp_t*, const sockaddr*, unsigned int) { return unsupported(); }
  int uv_listen(uv_stream_t*, int, uv_connection_cb) { return unsupported(); }
  int uv_accept(uv_stream_t*, uv_stream_t*) { return unsupported(); }
  int uv_tcp_nodelay(uv_tcp_t*, int) { return 0; }
  int uv_tcp_keepalive(uv_tcp_t*, int, unsigned int) { return 0; }

  int uv_is_writable(const uv_stream_t* s) {
    auto* n = net_of(s);
    return n && n->open;
  }
  int uv_is_readable(const uv_stream_t* s) {
    return uv_is_writable(s);
  }
  int uv_read_start(uv_stream_t* s, uv_alloc_cb alloc, uv_read_cb read) {
    auto* n = net_of(s);
    if (!n) {
      return UV_ENOTCONN;
    }
    n->alloc = alloc;
    n->read = read;
    n->reading = true;
    if (!n->in.empty() || n->ended) {
      later(nullptr, [id = n->id] { deliver(id); });
    }
    return 0;
  }
  int uv_read_stop(uv_stream_t* s) {
    if (auto* n = net_of(s)) {
      n->reading = false;
    }
    return 0;
  }
  int uv_write(uv_write_t* req, uv_stream_t* s, const uv_buf_t bufs[], unsigned int count, uv_write_cb cb) {
    auto* n = net_of(s);
    if (!n || !n->open) {
      return UV_ENOTCONN;
    }
    req->type = UV_WRITE;
    req->handle = s;
    req->cb = cb;
    for (unsigned int i = 0; i < count; ++i) {
      for (std::size_t at = 0; at < bufs[i].len; at += write_chunk) {
        to_socket(n->ws, std::string(bufs[i].base + at, std::min(write_chunk, bufs[i].len - at)));
      }
    }
    writes.push_back({req, n->id});
    if (!pumping) {
      schedule(0);
    }
    return 0;
  }

  // ---- udp ----
  int uv_udp_init(uv_loop_t* loop, uv_udp_t* u) {
    init(loop, u, UV_UDP);
    net_new(base(u));
    return 0;
  }
  int uv_udp_try_send(uv_udp_t* u, const uv_buf_t bufs[], unsigned int count, const sockaddr* address) {
    auto* n = net_of(u);
    if (!n) {
      return UV_EBADF;
    }
    if (address) {
      std::memcpy(&n->peer, address, address->sa_family == AF_INET6 ? sizeof(sockaddr_in6) : sizeof(sockaddr_in));
    }
    std::string packet;
    for (unsigned int i = 0; i < count; ++i) {
      packet.append(bufs[i].base, bufs[i].len);
    }
    int size = (int)packet.size();
    if (!n->ws && now_ms() >= n->retry_at) {
      open_socket(*n, "/udp");
    }
    if (n->open) {
      if (backlog(*n) < (packet.size() <= datagram_small ? datagram_backlog : datagram_backlog_large)) {
        to_socket(n->ws, std::move(packet));
      }
      else {
        std::lock_guard<std::mutex> guard(link_debug.mutex);
        ++link_debug.dropped_out;
      }
    }
    else if (n->ws && n->out.size() < 64) {
      n->out.push_back(std::move(packet));
    }
    else {
      ++sent_nowhere;
    }
    return size;
  }
  int uv_udp_send(uv_udp_send_t* req, uv_udp_t* u, const uv_buf_t bufs[], unsigned int count, const sockaddr* address, uv_udp_send_cb cb) {
    int sent = uv_udp_try_send(u, bufs, count, address);
    if (sent < 0) {
      return sent;
    }
    req->type = UV_UDP_SEND;
    req->handle = u;
    req->cb = cb;
    later(nullptr, [req] { req->cb(req, 0); });
    return 0;
  }
  int uv_udp_recv_start(uv_udp_t* u, uv_alloc_cb alloc, uv_udp_recv_cb recv) {
    auto* n = net_of(u);
    if (!n) {
      return UV_EBADF;
    }
    n->alloc = alloc;
    n->recv = recv;
    n->reading = true;
    if (!n->in.empty()) {
      later(nullptr, [id = n->id] { deliver(id); });
    }
    return 0;
  }
  int uv_udp_recv_stop(uv_udp_t* u) {
    if (auto* n = net_of(u)) {
      n->reading = false;
    }
    return 0;
  }
  int uv_udp_bind(uv_udp_t*, const sockaddr*, unsigned int) { return unsupported(); }
  int uv_udp_getsockname(const uv_udp_t*, sockaddr*, int*) { return unsupported(); }
  int uv_udp_set_membership(uv_udp_t*, const char*, const char*, uv_membership) { return unsupported(); }
  int uv_udp_set_multicast_loop(uv_udp_t*, int) { return unsupported(); }
  int uv_udp_set_multicast_ttl(uv_udp_t*, int) { return unsupported(); }
  int uv_udp_set_multicast_interface(uv_udp_t*, const char*) { return unsupported(); }
  int uv_udp_set_broadcast(uv_udp_t*, int) { return unsupported(); }
  int uv_udp_set_ttl(uv_udp_t*, int) { return unsupported(); }

  // ---- addresses ----
  int uv_ip4_addr(const char* ip, int port, sockaddr_in* out) {
    *out = {};
    out->sin_family = AF_INET;
    out->sin_port = htons((std::uint16_t)port);
    return inet_pton(AF_INET, ip, &out->sin_addr) == 1 ? 0 : UV_EINVAL;
  }
  int uv_ip6_addr(const char* ip, int port, sockaddr_in6* out) {
    *out = {};
    out->sin6_family = AF_INET6;
    out->sin6_port = htons((std::uint16_t)port);
    return inet_pton(AF_INET6, ip, &out->sin6_addr) == 1 ? 0 : UV_EINVAL;
  }
  int uv_ip4_name(const sockaddr_in* in, char* out, std::size_t size) {
    return inet_ntop(AF_INET, &in->sin_addr, out, size) ? 0 : UV_ENOSPC;
  }
  int uv_ip6_name(const sockaddr_in6* in, char* out, std::size_t size) {
    return inet_ntop(AF_INET6, &in->sin6_addr, out, size) ? 0 : UV_ENOSPC;
  }
  // a page can't look names up and doesn't need to: every name is the relay
  int uv_getaddrinfo(uv_loop_t* loop, uv_getaddrinfo_t* req, uv_getaddrinfo_cb cb, const char*, const char* service, const addrinfo*) {
    req->type = UV_GETADDRINFO;
    req->loop = loop;
    req->cb = cb;
    struct both_t {
      addrinfo info;
      sockaddr_in address;
    };
    auto* both = (both_t*)std::calloc(1, sizeof(both_t));
    uv_ip4_addr("127.0.0.1", service ? std::atoi(service) : 0, &both->address);
    both->info.ai_family = AF_INET;
    both->info.ai_addr = (sockaddr*)&both->address;
    both->info.ai_addrlen = sizeof(sockaddr_in);
    req->addrinfo = &both->info;
    later(req, [req] { req->cb(req, 0, req->addrinfo); });
    return 0;
  }
  void uv_freeaddrinfo(addrinfo* info) {
    std::free(info);
  }

  // ---- files: the browser's are in memory, there is nothing to wait for ----
  int uv_fs_open(uv_loop_t* loop, uv_fs_t* req, const char* path, int flags, int mode, uv_fs_cb cb) {
    return file_done(req, loop, UV_FS_OPEN, cb, open(path, flags, mode));
  }
  int uv_fs_close(uv_loop_t* loop, uv_fs_t* req, uv_file fd, uv_fs_cb cb) {
    return file_done(req, loop, UV_FS_CLOSE, cb, close(fd));
  }
  int uv_fs_read(uv_loop_t* loop, uv_fs_t* req, uv_file fd, const uv_buf_t bufs[], unsigned int count, std::int64_t offset, uv_fs_cb cb) {
    ssize_t total = 0;
    for (unsigned int i = 0; i < count; ++i) {
      ssize_t n = offset < 0 ? read(fd, bufs[i].base, bufs[i].len) : pread(fd, bufs[i].base, bufs[i].len, offset + total);
      if (n < 0) {
        total = total ? total : -1;
        break;
      }
      total += n;
    }
    return file_done(req, loop, UV_FS_READ, cb, total);
  }
  int uv_fs_write(uv_loop_t* loop, uv_fs_t* req, uv_file fd, const uv_buf_t bufs[], unsigned int count, std::int64_t offset, uv_fs_cb cb) {
    ssize_t total = 0;
    for (unsigned int i = 0; i < count; ++i) {
      ssize_t n = offset < 0 ? write(fd, bufs[i].base, bufs[i].len) : pwrite(fd, bufs[i].base, bufs[i].len, offset + total);
      if (n < 0) {
        total = total ? total : -1;
        break;
      }
      total += n;
    }
    return file_done(req, loop, UV_FS_WRITE, cb, total);
  }
  int uv_fs_stat(uv_loop_t* loop, uv_fs_t* req, const char* path, uv_fs_cb cb) {
    struct stat s {};
    int r = stat(path, &s);
    fill_stat(req, s);
    return file_done(req, loop, UV_FS_STAT, cb, r);
  }
  int uv_fs_fstat(uv_loop_t* loop, uv_fs_t* req, uv_file fd, uv_fs_cb cb) {
    struct stat s {};
    int r = fstat(fd, &s);
    fill_stat(req, s);
    return file_done(req, loop, UV_FS_FSTAT, cb, r);
  }
  int uv_fs_unlink(uv_loop_t* loop, uv_fs_t* req, const char* path, uv_fs_cb cb) {
    return file_done(req, loop, UV_FS_UNLINK, cb, unlink(path));
  }
  int uv_fs_mkdir(uv_loop_t* loop, uv_fs_t* req, const char* path, int mode, uv_fs_cb cb) {
    return file_done(req, loop, UV_FS_MKDIR, cb, mkdir(path, mode));
  }
  int uv_fs_rename(uv_loop_t* loop, uv_fs_t* req, const char* from, const char* to, uv_fs_cb cb) {
    return file_done(req, loop, UV_FS_RENAME, cb, rename(from, to));
  }
  int uv_fs_scandir(uv_loop_t* loop, uv_fs_t* req, const char* path, int, uv_fs_cb cb) {
    auto* list = new listing_t;
    DIR* dir = opendir(path);
    int error = errno;
    while (dirent* e = dir ? readdir(dir) : nullptr) {
      std::string name = e->d_name;
      if (name != "." && name != "..") {
        list->entries.emplace_back(name, e->d_type == DT_DIR ? UV_DIRENT_DIR : UV_DIRENT_FILE);
      }
    }
    if (dir) {
      closedir(dir);
    }
    std::sort(list->entries.begin(), list->entries.end());
    ssize_t count = (ssize_t)list->entries.size();
    errno = error;
    int r = file_done(req, loop, UV_FS_SCANDIR, cb, dir ? count : -1);
    req->ptr = list;
    return r;
  }
  int uv_fs_scandir_next(uv_fs_t* req, uv_dirent_t* entry) {
    auto* list = (listing_t*)req->ptr;
    if (!list || list->next >= list->entries.size()) {
      return UV_EOF;
    }
    auto& e = list->entries[list->next++];
    entry->name = e.first.c_str();
    entry->type = e.second;
    return 0;
  }
  void uv_fs_req_cleanup(uv_fs_t* req) {
    std::erase_if(jobs, [&](auto& j) { return j.req == req; });
    if (req->fs_type == UV_FS_SCANDIR) {
      delete (listing_t*)req->ptr;
    }
    req->ptr = nullptr;
  }

  // ---- what a page doesn't have ----
  int uv_poll_init(uv_loop_t* loop, uv_poll_t* p, int) { init(loop, p, UV_POLL); return unsupported(); }
  int uv_poll_init_socket(uv_loop_t* loop, uv_poll_t* p, uv_os_sock_t) { init(loop, p, UV_POLL); return unsupported(); }
  int uv_poll_start(uv_poll_t*, int, uv_poll_cb) { return unsupported(); }
  int uv_poll_stop(uv_poll_t*) { return 0; }
  int uv_signal_init(uv_loop_t* loop, uv_signal_t* s) { init(loop, s, UV_SIGNAL); return 0; }
  int uv_signal_start(uv_signal_t*, uv_signal_cb, int) { return unsupported(); }
  int uv_signal_stop(uv_signal_t*) { return 0; }
  int uv_pipe_init(uv_loop_t* loop, uv_pipe_t* p, int) { init(loop, p, UV_NAMED_PIPE); return 0; }
  int uv_spawn(uv_loop_t*, uv_process_t*, const uv_process_options_t*) { return unsupported(); }
  int uv_process_kill(uv_process_t*, int) { return unsupported(); }
  int uv_kill(int, int) { return unsupported(); }
  uv_pid_t uv_process_get_pid(const uv_process_t*) { return 0; }
  int uv_fs_event_init(uv_loop_t* loop, uv_fs_event_t* e) { init(loop, e, UV_FS_EVENT); return 0; }
  int uv_fs_event_start(uv_fs_event_t*, uv_fs_event_cb, const char*, unsigned int) { return unsupported(); }
  int uv_fs_event_stop(uv_fs_event_t*) { return 0; }

  uv_buf_t uv_buf_init(char* data, unsigned int size) {
    uv_buf_t b;
    b.base = data;
    b.len = size;
    return b;
  }
  const char* uv_strerror(int error) {
    switch (error) {
    #define text(code, message) case UV_##code: return message;
      UV_ERRNO_MAP(text)
    #undef text
      default: return "unknown error";
    }
  }
  const char* uv_err_name(int error) {
    switch (error) {
    #define text(code, message) case UV_##code: return #code;
      UV_ERRNO_MAP(text)
    #undef text
      default: return "UNKNOWN";
    }
  }
}

// what the page's WebRTC says (fan_web_js_rtc_open), on the page's thread. Its socket is there: closing it takes the
// connection out of the page's list first
extern "C" {
  EMSCRIPTEN_KEEPALIVE void fan_web_rtc_offer(void* p, const char* text) {
    emscripten_websocket_send_utf8_text(((socket_t*)p)->ws, text);
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_rtc_drained(void* p) {
    measure(*(socket_t*)p);
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_rtc_opened(void* p) {
    auto& s = *(socket_t*)p;
    s.rtc_open = true;
    s.rtc_failed = 0;
    s.rtc_got = 0;
    std::lock_guard<std::mutex> guard(link_debug.mutex);
    link_debug.rtc = true;
  }
  // back to the WebSocket, and another try later: a network that lets no udp out won't soon
  EMSCRIPTEN_KEEPALIVE void fan_web_rtc_lost(void* p) {
    auto& s = *(socket_t*)p;
    fan_web_js_rtc_close(&s);
    s.rtc_open = s.rtc_offered = false;
    s.rtc_retry = now_ms() + (5'000 << std::min(s.rtc_failed++, 6));
    emscripten_websocket_send_utf8_text(s.ws, "fan: stop");
    std::lock_guard<std::mutex> guard(link_debug.mutex);
    link_debug.rtc = false;
  }
  EMSCRIPTEN_KEEPALIVE char* fan_web_rtc_room(int size) {
    rtc_room.resize((std::size_t)size);
    return rtc_room.data();
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_rtc_message(void* p, int size, int text) {
    auto& s = *(socket_t*)p;
    if (text) {
      link_answer(s, rtc_room.c_str());
    }
    else if (size) {
      double now = count_datagram((std::size_t)size);
      ++s.rtc_got;
      to_loop({.type = event_e::message, .id = s.id, .socket = &s, .data = rtc_room, .at = now});
    }
  }
}

// fan::network::udp_t::unsent_bytes
extern "C" std::size_t fan_web_udp_unsent(const uv_udp_t* u) {
  auto* n = net_of(u);
  return n ? backlog(*n) : 0;
}

// fan::network::connection_debug: "name\tvalue\n" lines, as many as fit
extern "C" int fan_web_connection_debug(char* out, int size) {
  auto& l = link_debug;
  std::lock_guard<std::mutex> guard(l.mutex);
  if (!l.count) {
    return 0;
  }
  std::string s;
  auto put = [&](const char* name, const char* format, auto... values) {
    char value[160];
    std::snprintf(value, sizeof(value), format, values...);
    s += std::string(name) + "\t" + value + "\n";
  };
  put("Stream goes over", "%s", l.rtc ? "WebRTC (UDP)" : "WebSocket (TCP)");
  if (l.relay_told) {
    put("Round trip, stream", "%.0f ms, worst %.0f", l.video.last, l.video.worst());
    put("Round trip, network", "%.0f ms, worst %.0f", l.other.last, l.other.worst());
    put("Waiting at the server", "%.0f KB, peak %.0f, in its socket %.0f", l.relay_queue, l.relay_peak, l.relay_kernel);
    put("Dropped at the server", "%llu", (unsigned long long)l.relay_dropped);
    if (l.way_sent) {
      put("Lost from the server to here", "%llu of %llu", (unsigned long long)l.way_lost, (unsigned long long)l.way_sent);
    }
    put("Server sends", "%.0f kbit/s", l.relay_kbps);
  }
  put("Arrives here", "%.0f kbit/s, %.0f packets/s", l.kbps, l.rate);
  put("Longest silence", "%.0f ms, worst %.0f", l.silence.last, l.silence.worst());
  put("Page busy", "%.0f ms, worst %.0f", l.page.last, l.page.worst());
  put("Page to program", "%.0f ms, worst %.0f", l.handover.last, l.handover.worst());
  put("Packets not read yet", "%.0f, worst %.0f, dropped %llu", l.unread.last, l.unread.worst(), (unsigned long long)l.dropped_in);
  put("Waiting to go out", "%.0f KB, worst %.0f, dropped %llu", l.unsent.last, l.unsent.worst(), (unsigned long long)l.dropped_out);
  put("Sent from here", "%llu packets over WebRTC, %llu over WebSocket, %llu had no connection", (unsigned long long)sent_rtc.load(),
    (unsigned long long)sent_ws.load(), (unsigned long long)sent_nowhere.load());
  put("Stream reconnects", "%llu", (unsigned long long)l.reconnects);
  s += l.page_lines;
  int n = std::min((int)s.size(), size - 1);
  std::memcpy(out, s.data(), n);
  out[n] = 0;
  return n;
}

#endif

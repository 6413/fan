module;

#include <cstdint>
#include <cstring>
#include <uv.h>
#undef min
#undef max
#include <openssl/evp.h>
#include <openssl/sha.h>
#if defined(FAN_WEB_RTC)
  #include <rtc/rtc.h>
#endif
#if defined(__linux__)
  #include <linux/sockios.h>
  #include <sys/ioctl.h>
#endif

module fan.network.web_relay;

import std;

namespace fan::network {
  namespace {
    constexpr std::size_t header_max = 16 * 1024;
    constexpr std::size_t message_max = 1 << 20;
    // this much waiting to go out one way stops reading the other side, until it is down to low
    constexpr std::size_t high = 1 << 20;
    constexpr std::size_t low = 256 * 1024;
    // a slow browser loses datagrams instead of getting them seconds late (one that does not tell what has arrived)
    constexpr std::size_t datagrams_high = 512 * 1024;
    // Datagrams on their way to the page, counted by what it says has arrived. A lost packet stops a tcp connection for up
    // to a quarter second, then all of it comes at once: nothing is thrown away for that. Only when they have come late
    // for longer than this the line is slower than the stream, and from then until they are in time again at most this
    // many seconds of what the line carries are on the way, at least a large keyframe. Without it a line a little slower
    // than the stream filled the system's and the proxy's buffers with megabytes, everything came over a second late
    constexpr std::uint64_t late_ms = 150, late_long_ms = 400;
    constexpr double ahead_seconds = 0.2;
    // a channel of WebRTC: this much not sent yet and more is dropped
    constexpr std::size_t rtc_high = 64 * 1024;
    // Datagrams for a channel go out evenly. A small rented server stands still for a tenth of a second now and then:
    // all that came meanwhile, half a megabyte, went out at once then and was more than the browser's socket holds.
    // This many bytes in a ms, or three times what the stream has when that is more.
    // What waits is late, not lost: the page's own upload or a hiccup holds it up for a moment, then it is caught up.
    // Dropped for that, the picture broke though the line had lost nothing. Only when it has waited longer than
    // rtc_wait for longer than late_long the line is slower than the stream: from then on what waits longer than
    // rtc_wait_slow goes, until a second went by without any
    constexpr double rtc_pace = 10'000, rtc_burst = 48 * 1024;
    constexpr std::uint64_t rtc_wait_ns = 150'000'000;
    constexpr std::uint64_t rtc_wait_slow_ns = 50'000'000, rtc_slow_ns = 1'000'000'000;
    constexpr std::size_t rtc_most = 4 << 20;
    constexpr double ahead_min = 320 * 1024, ahead_max = 2 << 20;

    enum op_e : std::uint8_t { op_more = 0, op_text = 1, op_binary = 2, op_close = 8, op_ping = 9, op_pong = 10 };
    enum class mode_e { http, connecting, tcp, udp };

    struct conn_t;
    void data_from_target(conn_t* c, const char* data, std::size_t size);
  }

  struct web_relay_t::state_t {
    options_t options;
    uv_loop_t* loop = nullptr;
    uv_tcp_t listener;
    uv_timer_t timer;
    sockaddr_storage target {};
    std::unordered_set<conn_t*> clients;
    int open_handles = 2;
    int next_id = 1;
  #if defined(FAN_WEB_RTC)
    // libdatachannel calls from its own threads: what it says is picked up in the loop
    struct rtc_event_t {
      enum kind_e { answer, opened, closed, message, text } kind;
      int peer;
      int channel;
      std::string data;
    };
    std::mutex rtc_mutex;
    std::vector<rtc_event_t> rtc_events;
    uv_async_t rtc_wake;
    uv_timer_t rtc_timer; // runs while something waits for its turn
    bool rtc = false;
  #endif
    bool stopping = false;

    void handle_closed() {
      if (--open_handles == 0) {
        delete this;
      }
    }
  };

  namespace {
    using state_t = web_relay_t::state_t;

    struct conn_t {
      state_t* relay;
      uv_tcp_t browser;
      union {
        uv_tcp_t tcp;
        uv_udp_t udp;
      } target;
      uv_connect_t connect;
      bool has_target = false;
      bool closing = false;
      bool ending = false; // closes when all is written
      bool browser_paused = false;
      bool target_paused = false;
      int handles = 1;
      mode_e mode = mode_e::http;
      std::string in;
      std::string message; // of more than one frame
      std::string accept_key;
      std::uint64_t heard = 0;
      bool pinged = false;
      // for the page's debug numbers and the log
      int id = 0;
      std::uint64_t dropped = 0, sent = 0;
      std::uint64_t rtc_count = 0; // datagrams given to the channel, the page counts what came
      std::uint64_t rtc_sent = 0; // of its own: `sent` is held against what the page says has arrived by the WebSocket
      std::uint64_t probed_dropped = 0, probed_sent = 0, probed_at = 0, logged_at = 0;
      std::size_t queue_peak = 0;
      std::uint64_t arrived = 0; // bytes, by the page
      std::uint64_t arrived_then = 0, arrived_at = 0;
      double line = 0; // bytes a second that arrive
      bool counts = false; // the page tells
      std::deque<std::pair<std::uint64_t, std::uint64_t>> on_way; // `sent` after a datagram, and when it was sent
      std::uint64_t trip = 0;       // the shortest time one took to get there and be told, ms
      std::uint64_t late_since = 0; // 0: they come in time
      std::string host; // what the browser calls this server
      int peer = -1;    // its WebRTC connection
      int channel = -1; // open: the datagrams go here
      std::deque<std::pair<std::uint64_t, std::string>> rtc_queue; // since when, ns
      std::size_t rtc_waiting = 0; // bytes in it
      std::uint64_t rtc_late_since = 0; // ns, 0: nothing waits too long
      std::uint64_t rtc_slow_at = 0; // ns, when something last waited too long on a line slower than the stream. 0: it is not
      double rtc_room = 0;         // bytes that may go now
      std::uint64_t rtc_room_at = 0;
      double rtc_rate = 0;         // bytes in a ms that come
      std::uint64_t rtc_came = 0, rtc_came_at = 0;
      char buffer[65536];

      uv_stream_t* browser_stream() { return reinterpret_cast<uv_stream_t*>(&browser); }
      uv_stream_t* target_stream() { return reinterpret_cast<uv_stream_t*>(&target.tcp); }
    };

    void handle_closed(uv_handle_t* h) {
      auto* c = static_cast<conn_t*>(h->data);
      if (--c->handles) {
        return;
      }
      auto* relay = c->relay;
      delete c;
      relay->handle_closed();
    }
    void rtc_close(conn_t* c);
    void close(conn_t* c) {
      if (c->closing) {
        return;
      }
      c->closing = true;
      rtc_close(c);
      c->relay->clients.erase(c);
      uv_close(reinterpret_cast<uv_handle_t*>(&c->browser), handle_closed);
      if (c->has_target) {
        uv_close(reinterpret_cast<uv_handle_t*>(&c->target), handle_closed);
      }
    }

    void alloc(uv_handle_t* h, std::size_t, uv_buf_t* buf) {
      auto* c = static_cast<conn_t*>(h->data);
      *buf = uv_buf_init(c->buffer, sizeof(c->buffer));
    }
    void read_browser(uv_stream_t* s, ssize_t size, const uv_buf_t* buf);
    void read_target(uv_stream_t* s, ssize_t size, const uv_buf_t* buf) {
      auto* c = static_cast<conn_t*>(s->data);
      if (size > 0) {
        data_from_target(c, buf->base, (std::size_t)size);
      }
      else if (size < 0) {
        data_from_target(c, nullptr, 0);
      }
    }

    struct write_t {
      uv_write_t req;
      std::string data;
    };
    // the connection outlives its writes: libuv calls them back before the close
    void write(conn_t* c, uv_stream_t* to, std::string data) {
      if (c->closing) {
        return;
      }
      auto* w = new write_t;
      w->data = std::move(data);
      uv_buf_t buf = uv_buf_init(w->data.data(), (unsigned)w->data.size());
      int r = uv_write(&w->req, to, &buf, 1, [](uv_write_t* req, int status) {
        auto* c = static_cast<conn_t*>(req->handle->data);
        uv_stream_t* to = req->handle;
        delete reinterpret_cast<write_t*>(req);
        if (c->closing) {
          return;
        }
        if (status < 0) {
          close(c);
          return;
        }
        std::size_t waiting = uv_stream_get_write_queue_size(to);
        if (to == c->browser_stream()) {
          if (c->ending && waiting == 0) {
            close(c);
          }
          else if (c->target_paused && waiting < low) {
            c->target_paused = false;
            uv_read_start(c->target_stream(), alloc, read_target);
          }
        }
        else if (c->browser_paused && waiting < low) {
          c->browser_paused = false;
          uv_read_start(c->browser_stream(), alloc, read_browser);
        }
      });
      if (r < 0) {
        delete w;
        close(c);
      }
    }

    // ---- WebSocket ----
    void send_frame(conn_t* c, op_e op, const char* data, std::size_t size) {
      std::string frame;
      frame.reserve(size + 10);
      frame += (char)(0x80 | op);
      if (size < 126) {
        frame += (char)size;
      }
      else if (size < 65536) {
        frame += (char)126;
        frame += (char)(size >> 8);
        frame += (char)size;
      }
      else {
        frame += (char)127;
        for (int shift = 56; shift >= 0; shift -= 8) {
          frame += (char)((std::uint64_t)size >> shift);
        }
      }
      frame.append(data, size);
      write(c, c->browser_stream(), std::move(frame));
    }
    // 1000: a normal end, the page's connection reads as closed by the server
    void end_socket(conn_t* c, std::uint16_t code) {
      if (c->ending || c->closing) {
        return;
      }
      char body[2] = {(char)(code >> 8), (char)code};
      c->ending = true;
      send_frame(c, op_close, body, 2);
    }

    // ---- WebRTC ----
    // The page offers, in its WebSocket: "fan: offer\n<sdp>", and gets "fan: answer\n<sdp>". It opens one channel where
    // nothing is sent again or put in order. "fan: stop": it lost it, back to the WebSocket
  #if defined(FAN_WEB_RTC)
    void rtc_say(void* relay, state_t::rtc_event_t e) {
      auto* s = static_cast<state_t*>(relay);
      bool first;
      {
        std::lock_guard<std::mutex> guard(s->rtc_mutex);
        first = s->rtc_events.empty();
        s->rtc_events.push_back(std::move(e));
      }
      if (first) {
        uv_async_send(&s->rtc_wake);
      }
    }
    void rtc_close(conn_t* c) {
      if (c->channel >= 0) {
        rtcDeleteDataChannel(c->channel);
        c->channel = -1;
      }
      if (c->peer >= 0) {
        rtcDeletePeerConnection(c->peer);
        c->peer = -1;
      }
    }
    void rtc_offer(conn_t* c, std::string sdp) {
      using event_t = state_t::rtc_event_t;
      if (!c->relay->rtc || c->mode != mode_e::udp) {
        return;
      }
      rtc_close(c);
      rtcConfiguration config {};
      config.enableIceUdpMux = true;
      config.portRangeBegin = config.portRangeEnd = c->relay->options.rtc_port;
      int peer = rtcCreatePeerConnection(&config);
      if (peer < 0) {
        return;
      }
      c->peer = peer;
      rtcSetUserPointer(peer, c->relay);
      rtcSetGatheringStateChangeCallback(peer, [](int peer, rtcGatheringState state, void* relay) {
        if (state != RTC_GATHERING_COMPLETE) {
          return;
        }
        std::string sdp(16384, 0);
        int size = rtcGetLocalDescription(peer, sdp.data(), (int)sdp.size());
        sdp.resize(size > 0 ? size - 1 : 0);
        rtc_say(relay, {event_t::answer, peer, -1, std::move(sdp)});
      });
      rtcSetStateChangeCallback(peer, [](int peer, rtcState state, void* relay) {
        if (state == RTC_FAILED || state == RTC_CLOSED || state == RTC_DISCONNECTED) {
          rtc_say(relay, {event_t::closed, peer, -1, {}});
        }
      });
      rtcSetDataChannelCallback(peer, [](int peer, int channel, void* relay) {
        rtc_say(relay, {event_t::opened, peer, channel, {}});
      });
      if (rtcSetRemoteDescription(peer, sdp.c_str(), "offer") < 0) {
        rtc_close(c);
      }
    }
    void rtc_answer(conn_t* c, std::string sdp) {
      if (sdp.empty() || c->closing || c->ending) {
        return;
      }
      // Behind an address translation (a rented server mostly) this machine does not know the address it is reached
      // at. The browser does: it is what it called the server
      struct ask_t {
        uv_getaddrinfo_t req;
        state_t* relay;
        int peer;
        std::string sdp;
      };
      auto* ask = new ask_t {{}, c->relay, c->peer, std::move(sdp)};
      ask->req.data = ask;
      auto done = [](uv_getaddrinfo_t* req, int status, addrinfo* found) {
        std::unique_ptr<ask_t> ask(static_cast<ask_t*>(req->data));
        char ip[64] = {};
        if (status == 0 && found) {
          uv_ip4_name(reinterpret_cast<sockaddr_in*>(found->ai_addr), ip, sizeof(ip));
        }
        uv_freeaddrinfo(found);
        if (status == UV_ECANCELED) {
          return;
        }
        for (auto* c : ask->relay->clients) {
          if (c->peer != ask->peer || c->ending) {
            continue;
          }
          std::string& sdp = ask->sdp;
          if (ip[0] && sdp.find(std::string(" ") + ip + " ") == sdp.npos) {
            std::string line = "a=candidate:77 1 UDP 2113937151 " + std::string(ip) + " " +
              std::to_string(c->relay->options.rtc_port) + " typ host\r\n";
            std::size_t at = sdp.find("a=end-of-candidates");
            sdp.insert(at == sdp.npos ? sdp.size() : at, line);
          }
          std::string text = "fan: answer\n" + sdp;
          send_frame(c, op_text, text.data(), text.size());
          break;
        }
      };
      std::string host = c->host.substr(0, c->host.find(':'));
      bool plain = !host.empty() && host.size() < 254;
      for (unsigned char ch : host) {
        plain = plain && (std::isalnum(ch) || ch == '.' || ch == '-');
      }
      addrinfo hints {};
      hints.ai_family = AF_INET;
      hints.ai_socktype = SOCK_DGRAM;
      if (!plain || uv_getaddrinfo(c->relay->loop, &ask->req, done, host.c_str(), nullptr, &hints) != 0) {
        done(&ask->req, UV_EAI_NONAME, nullptr);
      }
    }
    void rtc_event(conn_t* c, state_t::rtc_event_t& e);
    void message_from_browser(conn_t* c, const char* data, std::size_t size);
    void rtc_pick_up(uv_async_t* async) {
      auto* s = static_cast<state_t*>(async->data);
      std::vector<state_t::rtc_event_t> events;
      {
        std::lock_guard<std::mutex> guard(s->rtc_mutex);
        events.swap(s->rtc_events);
      }
      for (auto& e : events) {
        // none: its connection is gone, or was opened again since
        auto found = std::ranges::find_if(s->clients, [&](conn_t* c) {
          return e.peer >= 0 ? c->peer == e.peer : c->channel == e.channel;
        });
        if (found != s->clients.end()) {
          rtc_event(*found, e);
        }
        else if (e.kind == e.opened) {
          rtcDeleteDataChannel(e.channel);
        }
      }
    }
    // what may go now of what waits, true when that was all
    bool rtc_flush(conn_t* c, std::uint64_t now) {
      double passed = (now - c->rtc_room_at) / 1e6;
      c->rtc_room = std::min(c->rtc_room + passed * std::max(rtc_pace, c->rtc_rate * 3), rtc_burst);
      c->rtc_room_at = now;
      auto pop = [&] {
        c->rtc_waiting -= c->rtc_queue.front().second.size();
        c->rtc_queue.pop_front();
      };
      while (!c->rtc_queue.empty()) {
        auto& [since, data] = c->rtc_queue.front();
        if (c->rtc_slow_at && now - c->rtc_slow_at > rtc_slow_ns) {
          c->rtc_slow_at = 0;
        }
        bool late = now - since > (c->rtc_slow_at ? rtc_wait_slow_ns : rtc_wait_ns);
        if (!late) {
          c->rtc_late_since = 0;
        }
        else if (!c->rtc_late_since) {
          c->rtc_late_since = now;
        }
        if (late && (c->rtc_slow_at || now - c->rtc_late_since > late_long_ms * 1'000'000)) {
          c->rtc_slow_at = now;
        }
        if (c->channel < 0 || c->rtc_waiting > rtc_most || (late && c->rtc_slow_at)) {
          ++c->dropped;
          pop();
          continue;
        }
        if (c->rtc_room <= 0 || rtcGetBufferedAmount(c->channel) >= (int)rtc_high) {
          return false;
        }
        if (rtcSendMessage(c->channel, data.data(), (int)data.size()) >= 0) {
          c->rtc_sent += data.size();
          ++c->rtc_count;
        }
        else {
          ++c->dropped;
        }
        c->rtc_room -= (double)data.size();
        pop();
      }
      c->rtc_late_since = 0;
      return true;
    }
    void rtc_turn(uv_timer_t* timer) {
      auto* s = static_cast<state_t*>(timer->data);
      std::uint64_t now = uv_hrtime();
      bool all = true;
      for (auto* c : s->clients) {
        if (!c->rtc_queue.empty()) {
          all = rtc_flush(c, now) && all;
        }
      }
      if (all) {
        uv_timer_stop(timer);
      }
    }
    void rtc_send(conn_t* c, const char* data, std::size_t size) {
      std::uint64_t now = uv_hrtime();
      c->rtc_came += size;
      if (now - c->rtc_came_at >= 1'000'000'000) {
        c->rtc_rate = c->rtc_came_at ? c->rtc_came / ((now - c->rtc_came_at) / 1e6) : 0;
        c->rtc_came = 0;
        c->rtc_came_at = now;
      }
      c->rtc_queue.emplace_back(now, std::string(data, size));
      c->rtc_waiting += size;
      c->queue_peak = std::max(c->queue_peak, c->rtc_waiting);
      auto* timer = &c->relay->rtc_timer;
      if (!rtc_flush(c, now) && !uv_is_active(reinterpret_cast<uv_handle_t*>(timer))) {
        uv_timer_start(timer, rtc_turn, 1, 1);
      }
    }
  #else
    void rtc_close(conn_t*) {}
  #endif

    void data_from_target(conn_t* c, const char* data, std::size_t size) {
      if (c->ending || c->closing) {
        return;
      }
      if (!data) {
        end_socket(c, 1000);
        return;
      }
      send_frame(c, op_binary, data, size);
      if (!c->closing) {
        c->sent += size;
        if (c->counts) {
          std::uint64_t now = uv_now(c->relay->loop);
          if (c->on_way.empty() || now - c->on_way.back().second >= 5) {
            c->on_way.push_back({c->sent, now});
          }
        }
        c->queue_peak = std::max(c->queue_peak, uv_stream_get_write_queue_size(c->browser_stream()));
      }
      if (!c->closing && c->mode == mode_e::tcp && !c->target_paused && uv_stream_get_write_queue_size(c->browser_stream()) > high) {
        c->target_paused = true;
        uv_read_stop(c->target_stream());
      }
    }
    // The page asks once a second through each of its connections: "fan? <its time> <its own numbers>". The answer goes
    // the way of the data and waits behind it, so the time until it is back is what the data takes
    void probe(conn_t* c, std::string_view text, bool rtc = false) {
      std::uint64_t now = uv_now(c->relay->loop);
      std::size_t queue = uv_stream_get_write_queue_size(c->browser_stream());
      int kernel = 0;
    #if defined(FAN_WEB_RTC)
      if (rtc) {
        queue = c->rtc_waiting + (std::size_t)std::max(rtcGetBufferedAmount(c->channel), 0);
      }
    #endif
    #if defined(__linux__)
      uv_os_fd_t fd;
      if (uv_fileno(reinterpret_cast<uv_handle_t*>(&c->browser), &fd) == 0) {
        ioctl(fd, SIOCOUTQ, &kernel);
      }
    #endif
      double kbps = c->probed_at && now > c->probed_at ? (c->sent + c->rtc_sent - c->probed_sent) * 8.0 / (now - c->probed_at) : 0;
      std::uint64_t lost = c->dropped - c->probed_dropped;
      std::size_t peak = std::max(c->queue_peak, queue);
      auto number = [](double v) { return std::to_string((long long)v); };
      text.remove_prefix(std::min<std::size_t>(text.size(), 5));
      std::string_view time = text.substr(0, text.find(' '));
      // sent back as it came: only a number
      if (time.empty() || time.size() > 24 || time.find_first_not_of("0123456789.") != time.npos) {
        return;
      }
      std::string answer = "fan! " + std::string(time) + " " + number(queue / 1024.0) + " " + number(peak / 1024.0) + " " +
        number(kernel / 1024.0) + " " + std::to_string(c->dropped) + " " + number(kbps);
      if (c->mode == mode_e::udp && c->relay->options.log) {
        std::string page(text.substr(time.size(), 360));
        for (char& ch : page) {
          ch = ch >= ' ' && ch < 127 ? ch : ' ';
        }
        double trip = 0;
        if (auto at = page.find("trip "); at != page.npos) {
          trip = std::strtod(page.c_str() + at + 5, nullptr);
        }
        bool slow = lost || peak > 128 * 1024 || trip > 200;
        std::uint64_t quiet = now - c->logged_at;
        if ((slow && quiet > 10'000) || (kbps > 1000 && quiet > 300'000)) {
          c->logged_at = now;
          c->relay->options.log("web client " + std::to_string(c->id) + (rtc ? " WebRTC" : "") + (slow ? " SLOW" : " fine") + ": sends " + number(kbps) +
            " kbit/s, waiting " + number(queue / 1024.0) + " KB (peak " + number(peak / 1024.0) + "), in the socket " +
            number(kernel / 1024.0) + " KB, dropped " + std::to_string(lost) + " now, " + std::to_string(c->dropped) +
            " in all. The page:" + page);
        }
      }
      c->probed_at = now;
      c->probed_sent = c->sent + c->rtc_sent;
      c->probed_dropped = c->dropped;
      c->queue_peak = 0;
    #if defined(FAN_WEB_RTC)
      if (rtc) {
        answer += " " + std::to_string(c->rtc_count);
        rtcSendMessage(c->channel, answer.c_str(), -1); // -1: text
        return;
      }
    #endif
      send_frame(c, op_text, answer.data(), answer.size());
    }
    // "fan+ <bytes of datagrams the page has got>"
    void arrived(conn_t* c, std::string_view text) {
      std::uint64_t bytes = 0;
      auto [end, failed] = std::from_chars(text.data() + 5, text.data() + text.size(), bytes);
      if (failed != std::errc() || bytes < c->arrived || bytes > c->sent) {
        return;
      }
      std::uint64_t now = uv_now(c->relay->loop);
      c->arrived = bytes;
      while (!c->on_way.empty() && c->on_way.front().first <= bytes) {
        std::uint64_t took = now - c->on_way.front().second;
        c->trip = c->trip ? std::min(c->trip, std::max<std::uint64_t>(took, 1)) : std::max<std::uint64_t>(took, 1);
        c->on_way.pop_front();
      }
      if (!c->counts) {
        c->counts = true;
        c->arrived_then = bytes;
        c->arrived_at = now;
      }
      else if (now - c->arrived_at >= 200) {
        double rate = (bytes - c->arrived_then) * 1000.0 / (now - c->arrived_at);
        c->line = rate > c->line ? rate : c->line + (rate - c->line) * 0.3;
        c->arrived_then = bytes;
        c->arrived_at = now;
      }
    }
  #if defined(FAN_WEB_RTC)
    void rtc_event(conn_t* c, state_t::rtc_event_t& e) {
      using event_t = state_t::rtc_event_t;
      switch (e.kind) {
      case event_t::answer:
        rtc_answer(c, std::move(e.data));
        break;
      case event_t::opened: {
        if (c->channel >= 0) {
          rtcDeleteDataChannel(e.channel);
          break;
        }
        c->channel = e.channel;
        c->rtc_count = 0;
        rtcSetUserPointer(e.channel, c->relay);
        rtcSetClosedCallback(e.channel, [](int channel, void* relay) {
          rtc_say(relay, {event_t::closed, -1, channel, {}});
        });
        rtcSetMessageCallback(e.channel, [](int channel, const char* data, int size, void* relay) {
          if (size < 0) {
            rtc_say(relay, {event_t::text, -1, channel, data});
          }
          else {
            rtc_say(relay, {event_t::message, -1, channel, std::string(data, (std::size_t)size)});
          }
        });
        if (c->relay->options.log) {
          c->relay->options.log("web client " + std::to_string(c->id) + ": its datagrams go over WebRTC");
        }
        break;
      }
      case event_t::closed:
        if (c->channel >= 0 && c->relay->options.log) {
          c->relay->options.log("web client " + std::to_string(c->id) + ": WebRTC closed, back to the WebSocket");
        }
        rtc_close(c);
        break;
      case event_t::message:
        message_from_browser(c, e.data.data(), e.data.size());
        break;
      case event_t::text:
        if (e.data.starts_with("fan? ") && c->channel >= 0) {
          probe(c, e.data, true);
        }
        break;
      }
    }
  #endif

    // small ones (sound, answers) get through where a picture's packets don't
    bool room_for(conn_t* c, std::size_t size) {
      if (!c->counts) {
        return uv_stream_get_write_queue_size(c->browser_stream()) < datagrams_high;
      }
      std::uint64_t now = uv_now(c->relay->loop);
      if (c->on_way.empty() || now - c->on_way.front().second <= c->trip + late_ms) {
        c->late_since = 0;
      }
      else if (!c->late_since) {
        c->late_since = now;
      }
      double most = c->late_since && now - c->late_since > late_long_ms ?
        std::clamp(c->line * ahead_seconds, ahead_min, ahead_max) : ahead_max;
      return c->sent - c->arrived < most * (size < 600 ? 2 : 1);
    }
    void message_from_browser(conn_t* c, const char* data, std::size_t size) {
      if (c->mode == mode_e::udp) {
        if (size <= 65507) {
          uv_buf_t buf = uv_buf_init(const_cast<char*>(data), (unsigned)size);
          uv_udp_try_send(&c->target.udp, &buf, 1, nullptr);
        }
        return;
      }
      write(c, c->target_stream(), std::string(data, size));
      if (!c->closing && !c->browser_paused && uv_stream_get_write_queue_size(c->target_stream()) > high) {
        c->browser_paused = true;
        uv_read_stop(c->browser_stream());
      }
    }

    void read_frames(conn_t* c) {
      std::size_t at = 0;
      while (!c->closing && !c->ending) {
        auto* p = reinterpret_cast<std::uint8_t*>(c->in.data()) + at;
        std::size_t left = c->in.size() - at;
        if (left < 2) {
          break;
        }
        bool last = p[0] & 0x80;
        auto op = (op_e)(p[0] & 0x0f);
        std::uint64_t size = p[1] & 0x7f;
        std::size_t head = 2;
        if (size == 126) {
          if (left < 4) {
            break;
          }
          size = (std::uint64_t)p[2] << 8 | p[3];
          head = 4;
        }
        else if (size == 127) {
          if (left < 10) {
            break;
          }
          size = 0;
          for (int i = 0; i < 8; ++i) {
            size = size << 8 | p[2 + i];
          }
          head = 10;
        }
        // a browser masks everything it sends, and says nothing in the reserved bits without being asked to
        if (!(p[1] & 0x80) || (p[0] & 0x70) || size > message_max || (op >= op_close && (size > 125 || !last))) {
          end_socket(c, 1002);
          break;
        }
        if (left < head + 4 + size) {
          break;
        }
        const std::uint8_t* mask = p + head;
        std::uint8_t* data = p + head + 4;
        for (std::size_t i = 0; i < size; ++i) {
          data[i] ^= mask[i & 3];
        }
        at += head + 4 + (std::size_t)size;
        auto* text = reinterpret_cast<const char*>(data);
        switch (op) {
        case op_binary:
        case op_text:
          if (last && op == op_text && std::string_view(text, (std::size_t)size).starts_with("fan? ")) {
            probe(c, std::string_view(text, (std::size_t)size));
          }
          else if (last && op == op_text && std::string_view(text, (std::size_t)size).starts_with("fan+ ")) {
            arrived(c, std::string_view(text, (std::size_t)size));
          }
          else if (op == op_text && std::string_view(text, (std::size_t)size).starts_with("fan: ")) {
          #if defined(FAN_WEB_RTC)
            std::string_view said(text, (std::size_t)size);
            if (last && said.starts_with("fan: offer\n")) {
              rtc_offer(c, std::string(said.substr(11)));
            }
            else if (said == "fan: stop") {
              rtc_close(c);
            }
          #endif
          }
          else if (last) {
            message_from_browser(c, text, (std::size_t)size);
          }
          else {
            c->message.assign(text, (std::size_t)size);
          }
          break;
        case op_more:
          if (c->message.size() + size > message_max) {
            end_socket(c, 1009);
            break;
          }
          c->message.append(text, (std::size_t)size);
          if (last) {
            message_from_browser(c, c->message.data(), c->message.size());
            c->message.clear();
          }
          break;
        case op_ping:
          send_frame(c, op_pong, text, (std::size_t)size);
          break;
        case op_pong:
          break;
        default:
          end_socket(c, 1000);
        }
      }
      c->in.erase(0, at);
    }

    // ---- http ----
    std::string_view trimmed(std::string_view s) {
      while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
      }
      while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) {
        s.remove_suffix(1);
      }
      return s;
    }
    std::string lower(std::string_view s) {
      std::string out(s);
      for (char& ch : out) {
        ch = ch >= 'A' && ch <= 'Z' ? (char)(ch + 32) : ch;
      }
      return out;
    }
    std::string_view mime(std::string_view name) {
      static constexpr std::pair<std::string_view, std::string_view> types[] = {
        {".html", "text/html; charset=utf-8"}, {".js", "text/javascript"}, {".wasm", "application/wasm"}, {".css", "text/css"},
        {".json", "application/json"}, {".png", "image/png"}, {".webp", "image/webp"}, {".svg", "image/svg+xml"}, {".ico", "image/x-icon"}
      };
      for (auto& [end, type] : types) {
        if (name.ends_with(end)) {
          return type;
        }
      }
      return "application/octet-stream";
    }
    void respond(conn_t* c, std::string_view status, std::string_view headers, std::string body, bool head_only) {
      std::string out = "HTTP/1.1 ";
      out += status;
      out += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nX-Content-Type-Options: nosniff\r\n";
      // the page keeps to itself: what browsers ask for before they give one shared memory, and with it threads
      out += "Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: credentialless\r\nCross-Origin-Resource-Policy: same-origin\r\n";
      out += headers;
      out += "\r\n";
      if (!head_only) {
        out += body;
      }
      write(c, c->browser_stream(), std::move(out));
    }
    void refuse(conn_t* c, std::string_view status) {
      c->ending = true;
      respond(c, status, "Connection: close\r\n", std::string(status), false);
    }

    void serve_file(conn_t* c, std::string_view path, std::string_view known, bool head_only) {
      path = path.substr(0, path.find_first_of("?#"));
      std::string name(path == "/" ? "/index.html" : path);
      // only plain names: nothing that could lead out of the folder, or to a hidden file
      bool plain = name[0] == '/' && name.find("/.") == name.npos && name.find("//") == name.npos;
      for (unsigned char ch : name) {
        plain = plain && (std::isalnum(ch) || std::strchr("/._-", ch)) && ch;
      }
      std::error_code failed;
      auto file = std::filesystem::path(c->relay->options.directory) / name.substr(1);
      if (c->relay->options.directory.empty() || !plain || !std::filesystem::is_regular_file(file, failed)) {
        respond(c, "404 Not Found", "", "not found", head_only);
        return;
      }
      auto size = std::filesystem::file_size(file, failed);
      auto changed = std::filesystem::last_write_time(file, failed).time_since_epoch().count();
      std::string tag = "\"" + std::to_string(size) + "-" + std::to_string((long long)changed) + "\"";
      // asked for again every time, sent again only when it changed: a new build shows at once
      std::string headers = "Cache-Control: no-cache\r\nETag: " + tag + "\r\n";
      if (known.find(tag) != known.npos) {
        write(c, c->browser_stream(), "HTTP/1.1 304 Not Modified\r\n" + headers + "\r\n");
        return;
      }
      std::ifstream in(file, std::ios::binary);
      std::string body((std::size_t)size, 0);
      if (!in.read(body.data(), (std::streamsize)size)) {
        respond(c, "500 Internal Server Error", "", "could not read it", head_only);
        return;
      }
      headers += "Content-Type: " + std::string(mime(name)) + "\r\n";
      respond(c, "200 OK", headers, std::move(body), head_only);
    }

    void upgraded(conn_t* c, mode_e mode) {
      std::string text = c->accept_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
      std::uint8_t digest[SHA_DIGEST_LENGTH];
      SHA1(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), digest);
      char accept[32] = {};
      EVP_EncodeBlock(reinterpret_cast<std::uint8_t*>(accept), digest, sizeof(digest));
      c->mode = mode;
      write(c, c->browser_stream(), std::string("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Accept: ") + accept + "\r\n\r\n");
      if (c->closing) {
        return;
      }
      if (mode == mode_e::tcp) {
        uv_read_start(c->target_stream(), alloc, read_target);
      }
      uv_read_start(c->browser_stream(), alloc, read_browser);
      // it may ask for numbers (probe), and offer WebRTC. A page before this one passes over text
      std::string_view hello = "fan!";
    #if defined(FAN_WEB_RTC)
      if (mode == mode_e::udp && c->relay->rtc) {
        hello = "fan! rtc";
      }
    #endif
      send_frame(c, op_text, hello.data(), hello.size());
      // sent along with the request already
      read_frames(c);
    }

    // One address of 127.0.0.0/8 for each browser's address, made from it. All browsers came to the server from
    // 127.0.0.1, whatever it counts per address (failed passwords, default names) counted them as one.
    // Behind a proxy on this machine (Caddy, nginx) the browser is the last one in X-Forwarded-For, the proxy added
    // that. From elsewhere anyone could write the header, it is not looked at then. Empty: nothing to tell apart
    std::string address_for(conn_t* c, const std::string& forwarded) {
      auto* target = reinterpret_cast<const sockaddr_in*>(&c->relay->target);
      if (target->sin_family != AF_INET || (ntohl(target->sin_addr.s_addr) >> 24) != 127) {
        return {};
      }
      sockaddr_storage peer {};
      int size = sizeof(peer);
      if (uv_tcp_getpeername(&c->browser, reinterpret_cast<sockaddr*>(&peer), &size) != 0) {
        return {};
      }
      auto is_local = [](const sockaddr_storage& a) {
        if (a.ss_family == AF_INET) {
          return (ntohl(reinterpret_cast<const sockaddr_in&>(a).sin_addr.s_addr) >> 24) == 127;
        }
        return a.ss_family == AF_INET6 && IN6_IS_ADDR_LOOPBACK(&reinterpret_cast<const sockaddr_in6&>(a).sin6_addr);
      };
      if (is_local(peer)) {
        std::string last(trimmed(std::string_view(forwarded).substr(forwarded.find_last_of(',') + 1)));
        peer = {};
        if (last.empty() || (uv_ip4_addr(last.c_str(), 0, reinterpret_cast<sockaddr_in*>(&peer)) != 0 &&
          uv_ip6_addr(last.c_str(), 0, reinterpret_cast<sockaddr_in6*>(&peer)) != 0) || is_local(peer)) {
          return {};
        }
      }
      // of IPv6 the network, a machine changes the rest as it likes
      bool v4 = peer.ss_family == AF_INET;
      auto* bytes = v4 ? reinterpret_cast<const std::uint8_t*>(&reinterpret_cast<const sockaddr_in&>(peer).sin_addr) :
        reinterpret_cast<const std::uint8_t*>(&reinterpret_cast<const sockaddr_in6&>(peer).sin6_addr);
      std::uint32_t h = 2166136261u;
      for (int i = 0; i < (v4 ? 4 : 8); ++i) {
        h = (h ^ bytes[i]) * 16777619u;
      }
      return "127." + std::to_string(1 + h % 254) + "." + std::to_string(h >> 8 & 255) + "." + std::to_string(1 + (h >> 16) % 254);
    }

    void open_target(conn_t* c, bool udp, const std::string& forwarded = {}) {
      auto* address = reinterpret_cast<const sockaddr*>(&c->relay->target);
      int r;
      if (udp) {
        r = uv_udp_init(c->relay->loop, &c->target.udp);
      }
      else {
        r = uv_tcp_init(c->relay->loop, &c->target.tcp);
      }
      if (r != 0) {
        refuse(c, "502 Bad Gateway");
        return;
      }
      c->has_target = true;
      ++c->handles;
      reinterpret_cast<uv_handle_t*>(&c->target)->data = c;
      if (udp) {
        // connected: takes datagrams from the server only
        r = uv_udp_connect(&c->target.udp, address);
        if (r == 0) {
          int size = 4 << 20;
          uv_recv_buffer_size(reinterpret_cast<uv_handle_t*>(&c->target), &size);
          r = uv_udp_recv_start(&c->target.udp, alloc, [](uv_udp_t* u, ssize_t size, const uv_buf_t* buf, const sockaddr* from, unsigned flags) {
            auto* c = static_cast<conn_t*>(u->data);
            if (size > 0 && from && !(flags & UV_UDP_PARTIAL)) {
            #if defined(FAN_WEB_RTC)
              if (c->channel >= 0) {
                rtc_send(c, buf->base, (std::size_t)size);
                return;
              }
            #endif
              if (room_for(c, (std::size_t)size)) {
                data_from_target(c, buf->base, (std::size_t)size);
              }
              else {
                ++c->dropped;
              }
            }
          });
        }
        if (r == 0) {
          upgraded(c, mode_e::udp);
          return;
        }
        refuse(c, "502 Bad Gateway");
        return;
      }
      // the page's connection opens when this one does, so "refused" is refused there too
      c->mode = mode_e::connecting;
      uv_read_stop(c->browser_stream());
      uv_tcp_nodelay(&c->target.tcp, 1);
      // where this can't be done (macOS has only 127.0.0.1) it connects as before
      if (std::string own = address_for(c, forwarded); !own.empty()) {
        sockaddr_in from;
        uv_ip4_addr(own.c_str(), 0, &from);
        uv_tcp_bind(&c->target.tcp, reinterpret_cast<const sockaddr*>(&from), 0);
      }
      r = uv_tcp_connect(&c->connect, &c->target.tcp, address, [](uv_connect_t* req, int status) {
        auto* c = static_cast<conn_t*>(req->handle->data);
        if (c->closing) {
          return;
        }
        if (status < 0) {
          refuse(c, "502 Bad Gateway");
          return;
        }
        upgraded(c, mode_e::tcp);
      });
      if (r != 0) {
        refuse(c, "502 Bad Gateway");
      }
    }

    void read_requests(conn_t* c) {
      while (!c->closing && !c->ending && c->mode == mode_e::http) {
        std::size_t end = c->in.find("\r\n\r\n");
        if (std::min(end, c->in.size()) > header_max) {
          refuse(c, "431 Request Header Fields Too Large");
          return;
        }
        if (end == c->in.npos) {
          return;
        }
        std::string head = c->in.substr(0, end);
        c->in.erase(0, end + 4);

        std::unordered_map<std::string, std::string> headers;
        std::size_t line_end = head.find("\r\n");
        std::string_view first = std::string_view(head).substr(0, line_end);
        for (std::size_t at = line_end; at != head.npos;) {
          at += 2;
          std::size_t next = head.find("\r\n", at);
          std::string_view line = std::string_view(head).substr(at, next == head.npos ? head.npos : next - at);
          if (std::size_t colon = line.find(':'); colon != line.npos) {
            headers[lower(line.substr(0, colon))] = trimmed(line.substr(colon + 1));
          }
          at = next;
        }
        std::size_t a = first.find(' '), b = first.rfind(' ');
        if (a == first.npos || a == b || !first.substr(b + 1).starts_with("HTTP/1.")) {
          refuse(c, "400 Bad Request");
          return;
        }
        std::string_view method = first.substr(0, a), path = first.substr(a + 1, b - a - 1);
        if ((method != "GET" && method != "HEAD") || headers.contains("transfer-encoding") ||
          (headers.contains("content-length") && headers["content-length"] != "0") || path.empty() || path[0] != '/') {
          refuse(c, "405 Method Not Allowed");
          return;
        }
        if (lower(headers["upgrade"]) == "websocket") {
          // only this page's own scripts: another site's page would come with its own address here
          std::string_view origin = headers["origin"];
          if (std::size_t scheme = origin.find("://"); scheme != origin.npos) {
            origin.remove_prefix(scheme + 3);
          }
          if (!headers["origin"].empty() && lower(origin) != lower(headers["host"])) {
            refuse(c, "403 Forbidden");
            return;
          }
          if ((path != "/fan/tcp" && path != "/fan/udp") || headers["sec-websocket-key"].empty() || !c->relay->options.target_port) {
            refuse(c, "404 Not Found");
            return;
          }
          c->accept_key = headers["sec-websocket-key"];
          c->host = headers["host"];
          open_target(c, path == "/fan/udp", headers["x-forwarded-for"]);
          return;
        }
        serve_file(c, path, headers["if-none-match"], method == "HEAD");
        if (lower(headers["connection"]) == "close") {
          c->ending = true;
        }
      }
    }

    void read_browser(uv_stream_t* s, ssize_t size, const uv_buf_t* buf) {
      auto* c = static_cast<conn_t*>(s->data);
      if (size < 0) {
        close(c);
        return;
      }
      if (size == 0 || c->ending) {
        return;
      }
      c->heard = uv_now(c->relay->loop);
      c->pinged = false;
      c->in.append(buf->base, (std::size_t)size);
      if (c->mode == mode_e::http) {
        read_requests(c);
      }
      else if (c->mode != mode_e::connecting) {
        read_frames(c);
      }
    }
  }

  std::string web_relay_t::start(const options_t& options) {
    stop();
    auto* s = new state_t;
    s->options = options;
    s->loop = options.loop ? options.loop : uv_default_loop();
    auto address = [](const std::string& ip, int port, sockaddr_storage& out) {
      return uv_ip4_addr(ip.c_str(), port, reinterpret_cast<sockaddr_in*>(&out)) == 0 ||
        uv_ip6_addr(ip.c_str(), port, reinterpret_cast<sockaddr_in6*>(&out)) == 0;
    };
    sockaddr_storage own {};
    if (!address(options.ip, options.port, own) || !address(options.target_ip, options.target_port, s->target)) {
      delete s;
      return "not an ip address";
    }
    uv_tcp_init(s->loop, &s->listener);
    uv_timer_init(s->loop, &s->timer);
    s->listener.data = s->timer.data = s;
    state = s;
    int r = uv_tcp_bind(&s->listener, reinterpret_cast<sockaddr*>(&own), 0);
    if (r == 0) {
      r = uv_listen(reinterpret_cast<uv_stream_t*>(&s->listener), 128, [](uv_stream_t* listener, int status) {
        auto* s = static_cast<state_t*>(listener->data);
        if (status < 0) {
          return;
        }
        auto* c = new conn_t;
        c->relay = s;
        c->id = s->next_id++;
        uv_tcp_init(s->loop, &c->browser);
        c->browser.data = c;
        c->heard = uv_now(s->loop);
        ++s->open_handles;
        s->clients.insert(c);
        if (uv_accept(listener, c->browser_stream()) != 0 || s->clients.size() > s->options.max_clients ||
          uv_read_start(c->browser_stream(), alloc, read_browser) != 0) {
          close(c);
          return;
        }
        uv_tcp_nodelay(&c->browser, 1);
      });
    }
    if (r != 0) {
      stop();
      return uv_strerror(r);
    }
  #if defined(FAN_WEB_RTC)
    if (options.rtc_port) {
      rtcInitLogger(RTC_LOG_NONE, nullptr);
      rtcSetThreadPoolSize(1);
      rtcSctpSettings sctp {};
      sctp.maxBurst = -1;
      // what a line slower than the stream has waiting: more is only later. It holds what is on the way too
      sctp.sendBufferSize = 512 * 1024;
      sctp.minRetransmitTimeoutMs = 40;
      rtcSetSctpSettings(&sctp);
      uv_async_init(s->loop, &s->rtc_wake, rtc_pick_up);
      uv_timer_init(s->loop, &s->rtc_timer);
      s->rtc_wake.data = s->rtc_timer.data = s;
      s->open_handles += 2;
      s->rtc = true;
    }
  #endif
    // a browser that is gone without a word, or never finishes asking, doesn't stay here
    uv_timer_start(&s->timer, [](uv_timer_t* timer) {
      auto* s = static_cast<state_t*>(timer->data);
      std::uint64_t now = uv_now(s->loop);
      for (auto* c : std::vector<conn_t*>(s->clients.begin(), s->clients.end())) {
        std::uint64_t quiet = now - c->heard;
        if (quiet > (c->mode == mode_e::tcp || c->mode == mode_e::udp ? 60'000u : 30'000u)) {
          close(c);
        }
        else if ((c->mode == mode_e::tcp || c->mode == mode_e::udp) && quiet > 20'000 && !c->pinged && !c->browser_paused) {
          c->pinged = true;
          send_frame(c, op_ping, "", 0);
        }
      }
    }, 10'000, 10'000);
    return {};
  }

  void web_relay_t::stop() {
    auto* s = std::exchange(state, nullptr);
    if (!s) {
      return;
    }
    for (auto* c : std::vector<conn_t*>(s->clients.begin(), s->clients.end())) {
      close(c);
    }
    auto done = [](uv_handle_t* h) { static_cast<state_t*>(h->data)->handle_closed(); };
    uv_close(reinterpret_cast<uv_handle_t*>(&s->listener), done);
    uv_close(reinterpret_cast<uv_handle_t*>(&s->timer), done);
  #if defined(FAN_WEB_RTC)
    if (s->rtc) {
      uv_close(reinterpret_cast<uv_handle_t*>(&s->rtc_wake), done);
      uv_close(reinterpret_cast<uv_handle_t*>(&s->rtc_timer), done);
    }
  #endif
  }

  std::size_t web_relay_t::clients() const {
    return state ? state->clients.size() : 0;
  }
}

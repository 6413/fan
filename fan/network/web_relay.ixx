module;

#include <cstdint>
#include <uv.h>
#undef min
#undef max

export module fan.network.web_relay;

import std;

// The door for browsers: a page can open neither tcp nor udp, only WebSockets. This serves the folder of a fan web build
// over http, and passes what the page's fan.network sends in WebSockets ("/fan/tcp" a connection, "/fan/udp" datagrams)
// on to one server, which sees ordinary tcp and udp clients. It never looks inside: with fan.network.crypto the page and
// the server talk encrypted through it.
// Plain http on this machine by default. Browsers want https for most of what a page does (video, the microphone), put
// one in front (Caddy, nginx), except for localhost
export namespace fan::network {
  struct web_relay_t {
    struct options_t {
      std::string ip = "127.0.0.1";
      std::uint16_t port = 8080;
      std::string directory; // the page, empty: only relays
      std::string target_ip = "127.0.0.1";
      std::uint16_t target_port = 0; // tcp and udp
      std::size_t max_clients = 1024;
      // a line when a browser's datagrams come late or get lost (at most one in 10 s each), and one every 5 minutes
      // of a busy one. Numbers only, no address
      std::function<void(const std::string&)> log;
      uv_loop_t* loop = nullptr; // the program's own loop, no thread is made. Null: libuv's default (fan.event's)
    };

    web_relay_t() = default;
    ~web_relay_t() { stop(); }
    web_relay_t(const web_relay_t&) = delete;
    web_relay_t& operator=(const web_relay_t&) = delete;

    // empty when it listens, else what went wrong
    std::string start(const options_t& options);
    // closes every connection. The loop has to run once more for the memory
    void stop();
    std::size_t clients() const;

    struct state_t;
    state_t* state = nullptr;
  };
}

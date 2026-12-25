// The server side of web/example/network.cpp: serves the page, and is the tcp and udp echo server it talks to.
// usage: web_relay <folder of the page> [port], then http://localhost:<port>
#include <coroutine>
import std;
import fan.event;
import fan.event.types;
import fan.network;
import fan.network.crypto;
import fan.network.web_relay;

using namespace fan::network;

fan::event::task_t echo(tcp_t& client) {
  crypto::x25519_key_t out {}, in {};
  out.fill(2);
  in.fill(1);
  client.enable_secure(out, in);
  while (auto data = co_await client.read_raw()) {
    // the second connection of the page is not encrypted: it is closed on its first bytes
    if (co_await client.write_raw(data.buffer) < 0) {
      break;
    }
  }
  client.reset();
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: web_relay <folder of the page> [port]\n");
    return 1;
  }
  web_relay_t relay;
  std::uint16_t port = argc > 2 ? (std::uint16_t)std::atoi(argv[2]) : 8080;
  std::string error = relay.start({.port = port, .directory = argv[1], .target_port = 7000});
  if (!error.empty()) {
    std::printf("could not listen on port %d: %s\n", port, error.c_str());
    return 1;
  }
  std::cout << "http://localhost:" << port << std::endl;
  auto tcp = tcp_listen({"127.0.0.1", 7000}, echo);
  auto udp = udp_listen({"127.0.0.1", 7000}, [](udp_t& socket, const udp_datagram_t& d) -> fan::event::task_t {
    co_await socket.send(d.data, d.sender);
  });
  fan::event::loop();
}

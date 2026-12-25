// fan.network in a page: the same tcp and udp code as on the desktop. The page is served by examples/network/web_relay.cpp,
// which also is the echo server this talks to
#include <coroutine>
import std;
import fan;

namespace gui = fan::graphics::gui;
using namespace fan::network;

std::vector<std::string> lines;
void say(const std::string& line) {
  lines.push_back(line);
  std::printf("%s\n", line.c_str());
}

fan::event::task_t tcp_test() {
  tcp_t tcp;
  if (int status = co_await tcp.connect("127.0.0.1", 7000); status != 0) {
    say("FAIL tcp connect: " + fan::event::strerror(status));
    co_return;
  }
  // both sides make the same keys here, a real program gets them from fan.network.crypto's handshake
  crypto::x25519_key_t out {}, in {};
  out.fill(1);
  in.fill(2);
  tcp.enable_secure(out, in);
  constexpr std::size_t size = 300'000, rounds = 40;
  auto start = fan::event::now();
  bool same = true;
  for (std::size_t round = 0; round < rounds; ++round) {
    buffer_t data(size);
    for (std::size_t i = 0; i < size; ++i) {
      data[i] = (char)(i * 31 + round);
    }
    if (int status = co_await tcp.write_raw(data); status < 0) {
      say("FAIL tcp write: " + fan::event::strerror(status));
      co_return;
    }
    auto back = co_await tcp.read(size);
    same = same && back && back.buffer == data;
  }
  f64_t seconds = (fan::event::now() - start) / 1e9;
  say(std::string(same ? "PASS" : "FAIL") + " tcp, encrypted: 12 MB there and back in " + std::to_string(seconds) + " s");
  tcp_t second;
  int status = co_await second.connect("127.0.0.1", 7000);
  co_await second.write_raw(std::string(64, (char)0xff));
  auto end = co_await second.read(1);
  say(std::string(status == 0 && !end ? "PASS" : "FAIL") + " the server's close is seen: " + fan::event::strerror((int)end.status));
}

fan::event::task_t udp_test() {
  static udp_t udp;
  static int received = 0, wrong = 0;
  static auto listener = udp.listen({"127.0.0.1", 7000}, [](udp_t&, const udp_datagram_t& d) -> fan::event::task_t {
    ++received;
    wrong += d.size() != 1200 || d.data[5] != d.data[1100];
    co_return;
  });
  // 1200 bytes 1500 times a second: a 15 Mbit/s stream
  constexpr int count = 6000;
  auto start = fan::event::now();
  for (int sent = 0; sent < count;) {
    int due = std::min<int>(count, (fan::event::now() - start) / 1e9 * 1500 + 1);
    for (; sent < due; ++sent) {
      co_await udp.send(buffer_t(1200, (char)sent), "127.0.0.1", 7000);
    }
    co_await fan::co_sleep(5);
  }
  co_await fan::co_sleep(500);
  say(std::string(received >= count * 0.99 && !wrong ? "PASS" : "FAIL") + " udp: " + std::to_string(received) + " of " + std::to_string(count) +
    " datagrams came back, " + std::to_string(wrong) + " wrong");
}

fan::event::task_t file_test() {
  co_await fan::io::file::async_write("/note.txt", std::string("written in a page"));
  say(std::string(co_await fan::io::file::async_read("/note.txt") == "written in a page" ? "PASS" : "FAIL") + " files");
  crypto::x25519_key_t a, a_public, b, b_public;
  std::uint8_t one[32], two[32];
  bool ok = crypto::x25519_keygen(a, a_public) && crypto::x25519_keygen(b, b_public) && crypto::x25519(a, b_public, one) &&
    crypto::x25519(b, a_public, two) && std::equal(one, one + 32, two) && a != b;
  say(std::string(ok ? "PASS" : "FAIL") + " key exchange");
}

fan::event::task_t http_test() {
  auto page = co_await http::get("http://localhost:8126/index.html");
  say(std::string(page && page->status_code == 200 && page->body.find("index.js") != std::string::npos ? "PASS" : "FAIL") + " http: " +
    (page ? std::to_string(page->body.size()) + " bytes" : page.error()));
  auto missing = co_await http::get("http://localhost:8126/not_here");
  auto nobody = co_await http::get("http://localhost:1/");
  say(std::string(missing && missing->status_code == 404 && !nobody ? "PASS" : "FAIL") + " http errors: " + (nobody ? "none" : nobody.error()));
}

int main() {
  fan::graphics::engine_t engine;
  static auto files = file_test();
  static auto tcp = tcp_test();
  static auto udp = udp_test();
  static auto http = http_test();
  engine.loop([&] {
    gui::set_next_window_pos(20);
    if (gui::begin("fan.network", nullptr, gui::window_flags_always_auto_resize)) {
      for (auto& line : lines) {
        gui::text(line);
      }
    }
    gui::end();
  });
}

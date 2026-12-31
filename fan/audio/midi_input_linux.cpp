// Linux' part of midi_input.h: a client of the kernel's sequencer, every keyboard and program that plays is connected to
// it. By the kernel's own interface, no library
#if defined(__linux__)

#include "midi_input.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <sound/asequencer.h>

namespace fan::audio::midi_os {
  static int seq = -1, own_client = -1, own_port = 0;
  static callback_t callback;

  static int woken() {
    static int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    return fd;
  }

  // f(client, port, name) for each that plays
  template <typename F>
  static void each_source(int fd, F f) {
    snd_seq_client_info client {};
    client.client = -1;
    while (ioctl(fd, SNDRV_SEQ_IOCTL_QUERY_NEXT_CLIENT, &client) >= 0) {
      std::string name(client.name, strnlen(client.name, sizeof(client.name)));
      // 0 is the system itself. The others only pass on what comes from elsewhere, each note would be there twice
      if (client.client == 0 || client.client == own_client || name.rfind("Midi Through", 0) == 0 || name.rfind("PipeWire", 0) == 0) {
        continue;
      }
      snd_seq_port_info port {};
      port.addr.client = (unsigned char)client.client;
      port.addr.port = (unsigned char)-1;
      while (ioctl(fd, SNDRV_SEQ_IOCTL_QUERY_NEXT_PORT, &port) >= 0) {
        constexpr unsigned plays = SNDRV_SEQ_PORT_CAP_READ | SNDRV_SEQ_PORT_CAP_SUBS_READ;
        if ((port.capability & plays) == plays && !(port.capability & SNDRV_SEQ_PORT_CAP_NO_EXPORT)) {
          f(port.addr.client, port.addr.port, name);
        }
      }
    }
  }

  std::vector<std::string> devices() {
    std::vector<std::string> names;
    int fd = seq >= 0 ? seq : ::open("/dev/snd/seq", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd >= 0) {
      int last = -1;
      each_source(fd, [&](int client, int, const std::string& name) {
        if (std::exchange(last, client) != client) {
          names.push_back(name);
        }
      });
      if (fd != seq) {
        ::close(fd);
      }
    }
    return names;
  }

  bool asks_first() { return false; }

  static std::size_t connect() {
    std::size_t count = 0;
    each_source(seq, [&](int client, int port, const std::string&) {
      snd_seq_port_subscribe s {};
      s.sender.client = (unsigned char)client;
      s.sender.port = (unsigned char)port;
      s.dest.client = (unsigned char)own_client;
      s.dest.port = (unsigned char)own_port;
      count += ioctl(seq, SNDRV_SEQ_IOCTL_SUBSCRIBE_PORT, &s) >= 0 || errno == EBUSY; // busy: it is connected already
    });
    return count;
  }

  std::size_t open(callback_t cb) {
    close();
    seq = ::open("/dev/snd/seq", O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (seq < 0) {
      return 0;
    }
    snd_seq_client_info client {};
    snd_seq_port_info port {};
    if (ioctl(seq, SNDRV_SEQ_IOCTL_CLIENT_ID, &own_client) < 0) {
      close();
      return 0;
    }
    client.client = own_client;
    if (ioctl(seq, SNDRV_SEQ_IOCTL_GET_CLIENT_INFO, &client) >= 0) {
      std::strcpy(client.name, "keyboard input");
      ioctl(seq, SNDRV_SEQ_IOCTL_SET_CLIENT_INFO, &client);
    }
    port.addr.client = (unsigned char)own_client;
    std::strcpy(port.name, "in");
    port.capability = SNDRV_SEQ_PORT_CAP_WRITE | SNDRV_SEQ_PORT_CAP_SUBS_WRITE;
    port.type = SNDRV_SEQ_PORT_TYPE_MIDI_GENERIC | SNDRV_SEQ_PORT_TYPE_APPLICATION;
    port.midi_channels = 16;
    if (ioctl(seq, SNDRV_SEQ_IOCTL_CREATE_PORT, &port) < 0) {
      close();
      return 0;
    }
    own_port = port.addr.port;
    callback = std::move(cb);
    std::size_t count = connect();
    if (!count) {
      close();
    }
    return count;
  }

  void close() {
    if (seq >= 0) {
      ::close(seq);
      seq = own_client = -1;
    }
    callback = nullptr;
  }

  void play_events(const unsigned char* data, std::size_t size, const callback_t& cb) {
    for (snd_seq_event e; size >= sizeof(e); data += sizeof(e), size -= sizeof(e)) {
      std::memcpy(&e, data, sizeof(e));
      auto say = [&](int status, int channel, int a, int b) { cb((std::uint8_t)(status | (channel & 15)), (std::uint8_t)(a & 127), (std::uint8_t)(b & 127)); };
      const auto& n = e.data.note;
      const auto& c = e.data.control;
      switch (e.type) {
      case SNDRV_SEQ_EVENT_NOTEON: say(0x90, n.channel, n.note, n.velocity); break;
      case SNDRV_SEQ_EVENT_NOTEOFF: say(0x80, n.channel, n.note, n.velocity); break;
      case SNDRV_SEQ_EVENT_KEYPRESS: say(0xa0, n.channel, n.note, n.velocity); break;
      case SNDRV_SEQ_EVENT_CONTROLLER: say(0xb0, c.channel, (int)c.param, c.value); break;
      case SNDRV_SEQ_EVENT_PGMCHANGE: say(0xc0, c.channel, c.value, 0); break;
      case SNDRV_SEQ_EVENT_CHANPRESS: say(0xd0, c.channel, c.value, 0); break;
      case SNDRV_SEQ_EVENT_PITCHBEND: say(0xe0, c.channel, (c.value + 8192) & 127, (c.value + 8192) >> 7); break;
      default:
        // a long message lies behind its event, in whole events' room
        if ((e.flags & SNDRV_SEQ_EVENT_LENGTH_MASK) == SNDRV_SEQ_EVENT_LENGTH_VARIABLE) {
          std::size_t more = ((e.data.ext.len & 0x3fffffffu) + sizeof(e) - 1) / sizeof(e) * sizeof(e);
          if (more > size - sizeof(e)) {
            return;
          }
          data += more;
          size -= more;
        }
      }
    }
  }

  void wait(int ms) {
    pollfd p[2] {{woken(), POLLIN, 0}, {seq, POLLIN, 0}}; // -1 is left out
    int ready = poll(p, 2, ms);
    if (p[0].revents) {
      std::uint64_t n;
      (void)!::read(p[0].fd, &n, sizeof(n));
    }
    if (seq >= 0 && p[1].revents) {
      alignas(8) unsigned char data[sizeof(snd_seq_event) * 128];
      ssize_t n = ::read(seq, data, sizeof(data));
      if (n > 0 && callback) {
        play_events(data, (std::size_t)n, callback);
      }
    }
    else if (seq >= 0 && ready == 0) {
      connect(); // nothing is played: a keyboard plugged in meanwhile
    }
  }

  void wake() {
    std::uint64_t one = 1;
    (void)!::write(woken(), &one, sizeof(one));
  }
}

#endif

#pragma once

// What Valve's controllers say and want to be told, as written in Linux' drivers/hid/hid-steam.c. No includes: used after
// import std, or after <cstdint>, <cstddef>, <cstring>, <initializer_list>
namespace fan::steam_controller {
  enum class kind_e { none, first, deck, second }; // 2015, Steam Deck, 2026

  inline kind_e kind_of(unsigned vendor, unsigned product) {
    if (vendor != 0x28de) { return kind_e::none; }
    switch (product) {
    case 0x1102: case 0x1142: return kind_e::first;
    case 0x1205: return kind_e::deck;
    case 0x1302: case 0x1303: case 0x1304: case 0x1305: return kind_e::second;
    }
    return kind_e::none;
  }
  // the interface with the sticks has a usage page of Valve's own, those that play mouse and keyboard don't
  inline bool is_controller_interface(const std::uint8_t* descriptor, std::size_t size) {
    for (std::size_t i = 0; i + 2 < size; ++i) {
      if (descriptor[i] == 0x06 && descriptor[i + 2] == 0xff) { return true; }
    }
    return false;
  }

  // a feature report: how many bytes of out are sent
  struct command_t { std::uint8_t bytes[65] {}; std::size_t size = 0; };
  inline command_t command(kind_e kind, std::initializer_list<std::uint8_t> said) {
    command_t out;
    out.bytes[0] = kind == kind_e::second ? 1 : 0;
    out.size = kind == kind_e::second ? 64 : 65;
    std::size_t at = 1;
    for (std::uint8_t b : said) { out.bytes[at++] = b; }
    return out;
  }
  // it stops being a mouse and keyboard
  inline command_t no_keys(kind_e kind) { return command(kind, {0x81}); }
  inline command_t no_mouse(kind_e kind) {
    return kind == kind_e::first ? command(kind, {0x87, 6, 7, 7, 0, 8, 7, 0}) : command(kind, {0x87, 6, 9, 0, 0, 71, 0, 0});
  }
  // and is one again
  inline command_t keys_again(kind_e kind) { return command(kind, {0x85}); }
  inline command_t mouse_again(kind_e kind) { return command(kind, {0x8e}); }

  enum class said_e { nothing, state, gone };

  template <typename state_t>
  said_e read(kind_e kind, const std::uint8_t* d, std::size_t size, state_t& s) {
    auto number = [d](int at) { return (std::int16_t)(d[at] | d[at + 1] << 8); };
    auto bit = [d, &s](int at, int which, std::uint16_t button) { if (d[at] >> which & 1) { s.buttons |= button; } };
    auto trigger = [&](int at) { int v = number(at); return (std::uint8_t)(v < 0 ? 0 : v >> 7); };
    if (kind == kind_e::second) {
      if (size >= 2 && d[0] == 0x79) { return d[1] == 1 ? said_e::gone : said_e::nothing; }
      if (size < 46 || (d[0] != 0x42 && d[0] != 0x45)) { return said_e::nothing; }
      s = {};
      bit(2, 0, state_t::a); bit(2, 1, state_t::b); bit(2, 2, state_t::x); bit(2, 3, state_t::y);
      bit(2, 5, state_t::right_stick); bit(2, 6, state_t::start); bit(3, 1, state_t::right_shoulder);
      bit(3, 2, state_t::down); bit(3, 3, state_t::right); bit(3, 4, state_t::left); bit(3, 5, state_t::up);
      bit(3, 6, state_t::back); bit(3, 7, state_t::left_stick); bit(4, 0, state_t::guide); bit(4, 3, state_t::left_shoulder);
      s.left_trigger = trigger(6); s.right_trigger = trigger(8);
      s.left_x = number(10); s.left_y = number(12); s.right_x = number(14); s.right_y = number(16);
      return said_e::state;
    }
    if (size < 60 || d[0] != 1 || d[1] != 0) { return said_e::nothing; }
    if (d[2] == 3) { return d[4] == 1 ? said_e::gone : said_e::nothing; }
    if (d[2] != (kind == kind_e::deck ? 9 : 1)) { return said_e::nothing; }
    state_t before = s;
    s = {};
    bit(8, 2, state_t::right_shoulder); bit(8, 3, state_t::left_shoulder);
    bit(8, 4, state_t::y); bit(8, 5, state_t::b); bit(8, 6, state_t::x); bit(8, 7, state_t::a);
    bit(9, 0, state_t::up); bit(9, 1, state_t::right); bit(9, 2, state_t::left); bit(9, 3, state_t::down);
    bit(9, 4, state_t::back); bit(9, 5, state_t::guide); bit(9, 6, state_t::start); bit(10, 6, state_t::left_stick);
    if (kind == kind_e::deck) {
      bit(11, 2, state_t::right_stick);
      s.left_trigger = trigger(44); s.right_trigger = trigger(46);
      s.left_x = number(48); s.left_y = number(50); s.right_x = number(52); s.right_y = number(54);
      return said_e::state;
    }
    // one stick: the right pad is the other
    bit(10, 2, state_t::right_stick);
    s.left_trigger = d[11]; s.right_trigger = d[12];
    s.right_x = number(20); s.right_y = number(22);
    // the left pad and the stick share a place, in turn when both are used
    if (!(d[10] >> 3 & 1)) { s.left_x = number(16); s.left_y = number(18); }
    else if (d[10] >> 7 & 1) { s.left_x = before.left_x; s.left_y = before.left_y; }
    return said_e::state;
  }
}

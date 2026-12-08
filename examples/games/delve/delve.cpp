// Cavern Delve: a cave-diving platformer on a falling-sand world, with LAN co-op.
// The host simulates the world, bombs and snakes; each player moves their own explorer.
#include <fan/utils/utility.h>
#include "assets.h"

import fan;
import std;
import fan.graphics.algorithm.raycast_grid; // grid_raycast, not re-exported by fan

namespace dv {
  namespace gui = fan::graphics::gui;

  constexpr int W = 336, H = 240, CELL = 4, CHUNK = 16;
  constexpr int CHW = W / CHUNK, CHH = H / CHUNK;
  constexpr int MAX_PLAYERS = 8;
  constexpr float G = 1100.f, JUMP = 290.f, PW = 9.f, PH = 14.f;
  constexpr float POT_W = 8.f, POT_H = 10.f;
  constexpr float NET_RATE = 1.f / 30.f, STEP = 1.f / 60.f;
  constexpr int BOMB_R = 9;
  constexpr float VIEW_H = 220.f, VIEW_MIN = 140.f, VIEW_MAX = 420.f; // world pixels visible vertically, Ctrl+wheel changes it
  constexpr int TQ = CELL;           // world texture texels per cell side (4x4 texels per cell)
  constexpr int TW = W * TQ, TH = H * TQ;
  constexpr float WHIP_TIME = 0.26f, WHIP_LASH = 0.15f, WHIP_COOLDOWN = 0.42f; // lash phase is the last WHIP_LASH seconds

  enum mat_e : std::uint8_t {
    EMPTY, BEDROCK, DIRT, STONE, WOOD, GOLD_ORE, PLANT, ROPE,
    SAND, GOLD, POWDER, WATER, OIL, ACID, LAVA, FIRE, SMOKE, STEAM, MAT_COUNT
  };
  enum kind_e : std::uint8_t { K_NONE, K_STATIC, K_POWDER, K_LIQUID, K_GAS, K_FIRE };
  struct mat_info_t {
    const char* name;
    std::uint8_t kind, density;
    std::uint16_t burn; // 1 in N chance per tick to catch fire next to fire, 0 = never
    std::uint32_t rgb;
    bool solid;         // blocks players, bombs and snakes
  };
  constexpr mat_info_t info[MAT_COUNT] = {
    {"Empty",     K_NONE,   0,   0,  0x000000, false},
    {"Bedrock",   K_STATIC, 255, 0,  0x2b2833, true},
    {"Dirt",      K_STATIC, 255, 0,  0x7a4f2e, true},
    {"Stone",     K_STATIC, 255, 0,  0x74747f, true},
    {"Wood",      K_STATIC, 255, 60, 0x9a6632, true},
    {"Gold ore",  K_STATIC, 255, 0,  0x7a4f2e, true},
    {"Plant",     K_STATIC, 255, 25, 0x3fae3f, true},
    {"Rope",      K_STATIC, 255, 12, 0xc8a060, false},
    {"Sand",      K_POWDER, 50,  0,  0xdcc27a, true},
    {"Gold",      K_POWDER, 60,  0,  0xffd040, false},
    {"Gunpowder", K_POWDER, 45,  1,  0x3c3c40, true},
    {"Water",     K_LIQUID, 10,  0,  0x2f6fd8, false},
    {"Oil",       K_LIQUID, 8,   4,  0x5a4424, false},
    {"Acid",      K_LIQUID, 12,  0,  0x8cff2a, false},
    {"Lava",      K_LIQUID, 20,  0,  0xff5a10, false},
    {"Fire",      K_FIRE,   1,   0,  0xffa020, false},
    {"Smoke",     K_GAS,    1,   0,  0x505058, false},
    {"Steam",     K_GAS,    1,   0,  0xc8d8e8, false},
  };
  constexpr std::uint8_t wand[10] = { SAND, WATER, OIL, LAVA, ACID, FIRE, POWDER, WOOD, PLANT, STONE };
  constexpr int off4[4] = { -W, W, -1, 1 };
  constexpr std::uint32_t player_colors[MAX_PLAYERS] = {
    0xd03030, 0x3070e0, 0x30b040, 0xe0c020, 0xa040d0, 0xe08020, 0x20c0c0, 0xe060a0
  };

  inline std::uint32_t hash2(int x, int y) {
    std::uint32_t h = (std::uint32_t)x * 374761393u + (std::uint32_t)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
  }

  struct ipt { int x = 0, y = 0; };
  struct expl_t { int x, y, r; };
  struct gen_out_t {
    fan::vec2 spawn, door;
    std::vector<fan::vec2> snakes, torches, pots, brutes, bats, giants;
  };

  //------------------------------------------------------------ world simulation
  struct world_t {
    std::vector<std::uint8_t> m = std::vector<std::uint8_t>(W * H, EMPTY);
    std::vector<std::uint32_t> stamp = std::vector<std::uint32_t>(W * H, 0);
    std::uint32_t tick = 0, rng = 0x9e3779b9u;
    std::vector<expl_t> pending, fired;

    std::uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
    bool one_in(std::uint32_t n) { return rnd() % n == 0; }
    static bool inside(int x, int y) { return x >= 0 && y >= 0 && x < W && y < H; }
    static bool inner(int x, int y) { return x >= 1 && y >= 1 && x < W - 1 && y < H - 1; }
    std::uint8_t get(int x, int y) const { return inside(x, y) ? m[y * W + x] : BEDROCK; }
    bool solid(int x, int y) const { return info[get(x, y)].solid; }
    void mv(int a, int b) { std::swap(m[a], m[b]); stamp[a] = stamp[b] = tick; }

    bool can_enter(std::uint8_t src, std::uint8_t dst) {
      if (dst == EMPTY) return true;
      std::uint8_t sk = info[src].kind, dk = info[dst].kind;
      if (dk == K_GAS || dk == K_FIRE) return sk == K_POWDER || sk == K_LIQUID;
      if (dk == K_LIQUID) {
        if (sk == K_POWDER) return (rnd() & 1) != 0;
        if (sk == K_LIQUID) return info[src].density > info[dst].density && one_in(3);
      }
      return false;
    }

    void ignite(int n) {
      if (m[n] == POWDER && one_in(4)) pending.push_back({ n % W, n / W, 3 });
      m[n] = FIRE;
      stamp[n] = tick;
    }

    void step() {
      ++tick;
      for (int y = H - 2; y >= 1; --y) {
        bool ltr = ((y + tick) & 1) != 0;
        for (int i = 1; i < W - 1; ++i) {
          int x = ltr ? i : W - 1 - i;
          int idx = y * W + x;
          std::uint8_t c = m[idx];
          if (c == EMPTY || stamp[idx] == tick) continue;
          switch (info[c].kind) {
          case K_STATIC: if (c == PLANT) update_plant(idx); break;
          case K_POWDER: update_powder(idx, c); break;
          case K_LIQUID: update_liquid(x, idx, c); break;
          case K_GAS: update_gas(idx, c); break;
          case K_FIRE: update_fire(idx); break;
          default: break;
          }
        }
      }
      int budget = 24;
      while (!pending.empty() && budget-- > 0) {
        expl_t e = pending.back();
        pending.pop_back();
        explode(e.x, e.y, e.r);
      }
    }

    void update_plant(int idx) {
      if (!one_in(10)) return;
      int n = idx + off4[rnd() % 4];
      if (m[n] == WATER) { m[n] = PLANT; stamp[n] = tick; }
    }

    void update_powder(int idx, std::uint8_t c) {
      int b = idx + W;
      if (can_enter(c, m[b])) { mv(idx, b); return; }
      int d = (rnd() & 1) ? 1 : -1;
      if (info[m[idx + d]].kind != K_STATIC && can_enter(c, m[b + d])) { mv(idx, b + d); return; }
      if (info[m[idx - d]].kind != K_STATIC && can_enter(c, m[b - d])) { mv(idx, b - d); }
    }

    bool react(int idx, std::uint8_t c) {
      if (c != LAVA && c != ACID) return false;
      for (int o : off4) {
        int n = idx + o;
        std::uint8_t t = m[n];
        if (c == LAVA) {
          if (t == WATER) { m[idx] = STONE; m[n] = STEAM; stamp[idx] = stamp[n] = tick; return true; }
          if (info[t].burn && one_in(info[t].burn)) ignite(n);
        }
        else {
          std::uint8_t k = info[t].kind;
          if ((k == K_STATIC || k == K_POWDER) && t != BEDROCK && t != GOLD_ORE && t != GOLD && one_in(6)) {
            m[n] = one_in(3) ? SMOKE : EMPTY;
            stamp[n] = tick;
            if (one_in(3)) { m[idx] = EMPTY; return true; }
          }
        }
      }
      return false;
    }

    void update_liquid(int x, int idx, std::uint8_t c) {
      if (react(idx, c)) return;
      if (c == LAVA && (tick & 1)) return;
      int b = idx + W;
      if (can_enter(c, m[b])) { mv(idx, b); return; }
      int d = (rnd() & 1) ? 1 : -1;
      if (can_enter(c, m[b + d])) { mv(idx, b + d); return; }
      if (can_enter(c, m[b - d])) { mv(idx, b - d); return; }
      int spread = c == WATER ? 5 : c == LAVA ? 1 : 3;
      // flow sideways only toward a spot it can drop from, so a settled surface stays still instead of shuffling
      for (int s = 0; s < 2; ++s, d = -d) {
        for (int k = 1; k <= spread; ++k) {
          int nx = x + d * k;
          if (nx < 1 || nx > W - 2) break;
          int n = idx + d * k;
          if (m[n] != EMPTY && info[m[n]].kind != K_GAS) break;
          if (can_enter(c, m[n + W])) { mv(idx, n); return; }
        }
      }
    }

    void update_gas(int idx, std::uint8_t c) {
      if (c == SMOKE ? one_in(90) : one_in(400)) {
        m[idx] = (c == STEAM && one_in(2)) ? WATER : EMPTY;
        stamp[idx] = tick;
        return;
      }
      int up = idx - W, d = (rnd() & 1) ? 1 : -1;
      if (m[up] == EMPTY) { mv(idx, up); return; }
      if (m[up + d] == EMPTY) { mv(idx, up + d); return; }
      if (m[idx + d] == EMPTY) mv(idx, idx + d);
    }

    void update_fire(int idx) {
      if (one_in(16)) { m[idx] = one_in(3) ? SMOKE : EMPTY; stamp[idx] = tick; return; }
      for (int o : off4) {
        int n = idx + o;
        std::uint8_t t = m[n];
        if (t == WATER) {
          m[idx] = STEAM;
          if (one_in(2)) m[n] = STEAM;
          stamp[idx] = stamp[n] = tick;
          return;
        }
        if (info[t].burn && one_in(info[t].burn)) ignite(n);
      }
      if (one_in(2)) {
        int up = idx - W + (int)(rnd() % 3) - 1;
        if (m[up] == EMPTY) mv(idx, up);
      }
    }

    void explode(int cx, int cy, int r) {
      for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
          int d2 = dx * dx + dy * dy;
          if (d2 > r * r) continue;
          int x = cx + dx, y = cy + dy;
          if (!inner(x, y)) continue;
          std::uint8_t& c = m[y * W + x];
          if (c == BEDROCK || c == GOLD) continue;
          if (c == GOLD_ORE) { c = GOLD; continue; }
          if (c == POWDER) { c = FIRE; continue; }
          float d = std::sqrt((float)d2);
          if (d > r - 1.5f && one_in(3)) c = FIRE;
          else if (one_in(9)) c = SMOKE;
          else c = EMPTY;
        }
      }
      fired.push_back({ cx, cy, r });
    }

    // edits shared by host and clients (clients apply digs locally for responsiveness)
    void dig(int cx, int cy) {
      for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx) {
        if (dx * dx + dy * dy > 5) continue;
        int x = cx + dx, y = cy + dy;
        if (!inner(x, y)) continue;
        std::uint8_t& c = m[y * W + x];
        if (c == GOLD_ORE) c = GOLD;
        else if (c == DIRT || c == SAND || c == POWDER || c == PLANT || c == WOOD || c == ROPE) c = EMPTY;
      }
    }
    void spray(std::uint8_t mat, int cx, int cy) {
      for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx) {
        if (dx * dx + dy * dy > 5) continue;
        int x = cx + dx, y = cy + dy;
        if (!inner(x, y)) continue;
        std::uint8_t& c = m[y * W + x];
        bool free = c == EMPTY || info[c].kind == K_GAS;
        if (free && (info[mat].kind == K_STATIC || one_in(2))) c = mat;
      }
    }
    void rope(int cx, int cy) {
      int top = cy;
      for (int k = 0; k < 32; ++k) {
        int y = cy - k;
        if (!inner(cx, y) || solid(cx, y)) break;
        m[y * W + cx] = ROPE;
        top = y;
      }
      (void)top;
      for (int k = 1; k < 24; ++k) {
        int y = cy + k;
        if (!inner(cx, y) || solid(cx, y)) break;
        m[y * W + cx] = ROPE;
      }
    }

    //---------------------------------------------------------- level generation
    void blob(int cx, int cy, int r, int from, std::uint8_t to) {
      for (int dy = -r; dy <= r; ++dy) for (int dx = -r; dx <= r; ++dx) {
        if (dx * dx + dy * dy > r * r - (int)(rnd() % (r + 1))) continue;
        int x = cx + dx, y = cy + dy;
        if (x < 3 || y < 3 || x >= W - 3 || y >= H - 3) continue;
        std::uint8_t& c = m[y * W + x];
        if (c == BEDROCK) continue;
        if (from < 0 || c == from) c = to;
      }
    }

    // finds bw x bh empty cells with solid ground under them inside room (rx, ry)
    // an empty 3x3 spot right under solid ceiling in a room
    bool find_ceiling(int rx, int ry, int start, ipt& out) {
      constexpr int B = 8, RW = 80, RH = 56;
      int x0 = B + rx * RW, y0 = B + ry * RH;
      for (int k = 0; k < RW - 3; ++k) {
        int x = x0 + 1 + (start + k) % (RW - 3);
        for (int y = y0 + 1; y < y0 + RH - 3; ++y) {
          bool ok = solid(x, y - 1);
          for (int yy = y; yy < y + 3 && ok; ++yy) for (int xx = x - 1; xx <= x + 1 && ok; ++xx) ok = get(xx, yy) == EMPTY;
          if (ok) { out = { x, y }; return true; }
        }
      }
      return false;
    }

    bool find_floor(int rx, int ry, int bw, int bh, int start, ipt& out) {
      constexpr int B = 8, RW = 80, RH = 56;
      int x0 = B + rx * RW, y0 = B + ry * RH;
      int span = RW - bw;
      for (int k = 0; k < span; ++k) {
        int x = x0 + (start + k) % span;
        for (int y = y0; y < y0 + RH - bh; ++y) {
          bool ok = true;
          for (int yy = y; yy < y + bh && ok; ++yy)
            for (int xx = x; xx < x + bw && ok; ++xx)
              ok = get(xx, yy) == EMPTY;
          for (int xx = x; xx < x + bw && ok; ++xx)
            ok = solid(xx, y + bh);
          if (ok) { out = { x, y + bh }; return true; }
        }
      }
      return false;
    }

    void generate(std::uint32_t seed, int depth, gen_out_t& out) {
      constexpr int B = 8, RW = 80, RH = 56;
      rng = seed ? seed : 1;
      for (int i = 0; i < 8; ++i) rnd();
      std::fill(m.begin(), m.end(), DIRT);
      std::fill(stamp.begin(), stamp.end(), 0);
      tick = 0;
      pending.clear();
      fired.clear();
      out = {};

      // path through the 4x4 rooms from top to bottom
      std::vector<ipt> path;
      bool on_path[4][4] = {};
      int cx = rnd() % 4, cy = 0, dir = (rnd() & 1) ? 1 : -1;
      path.push_back({ cx, cy });
      on_path[cy][cx] = true;
      while (true) {
        if (rnd() % 5 < 3) {
          int nx = cx + dir;
          if (nx >= 0 && nx < 4 && !on_path[cy][nx]) {
            cx = nx;
            path.push_back({ cx, cy });
            on_path[cy][cx] = true;
            continue;
          }
        }
        if (cy == 3) break;
        ++cy;
        path.push_back({ cx, cy });
        on_path[cy][cx] = true;
        dir = (rnd() & 1) ? 1 : -1;
      }

      // caves by cellular automata
      std::vector<std::uint8_t> open(W * H, 0), tmp(W * H, 0);
      for (int y = B; y < H - B; ++y) for (int x = B; x < W - B; ++x) {
        int rx = (x - B) / RW, ry = (y - B) / RH;
        open[y * W + x] = (int)(rnd() % 100) < (on_path[ry][rx] ? 47 : 40);
      }
      for (int it = 0; it < 4; ++it) {
        for (int y = B; y < H - B; ++y) for (int x = B; x < W - B; ++x) {
          int n = 0;
          for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            if (dx || dy) n += open[(y + dy) * W + x + dx];
          tmp[y * W + x] = n > 4 ? 1 : n < 4 ? 0 : open[y * W + x];
        }
        open.swap(tmp);
      }

      // guaranteed tunnels along the path, with ledges in the drops
      std::vector<ipt> ledges;
      auto room_center = [&](ipt r) {
        return ipt{ B + r.x * RW + RW / 2 + (int)(rnd() % 21) - 10, B + r.y * RH + RH / 2 + (int)(rnd() % 11) - 5 };
      };
      auto carve = [&](int px, int py, int r) {
        for (int dy = -r; dy <= r; ++dy) for (int dx = -r; dx <= r; ++dx) {
          int x = px + dx, y = py + dy;
          if (dx * dx + dy * dy <= r * r && x >= B && y >= B && x < W - B && y < H - B) open[y * W + x] = 1;
        }
      };
      ipt prev = room_center(path[0]);
      for (std::size_t i = 1; i < path.size(); ++i) {
        ipt next = room_center(path[i]);
        int steps = std::max(std::abs(next.x - prev.x), std::abs(next.y - prev.y));
        for (int s = 0; s <= steps; ++s) {
          carve(prev.x + (next.x - prev.x) * s / std::max(steps, 1), prev.y + (next.y - prev.y) * s / std::max(steps, 1), 5);
        }
        if (path[i].y != path[i - 1].y) {
          int side = (rnd() & 1) ? 1 : -1;
          for (int y = prev.y + 10; y < next.y - 6; y += 12) {
            int px = prev.x + (next.x - prev.x) * (y - prev.y) / std::max(next.y - prev.y, 1);
            for (int k = 1; k <= 4; ++k) ledges.push_back({ px + side * k, y });
            side = -side;
          }
        }
        prev = next;
      }

      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        std::uint8_t& c = m[y * W + x];
        if (x < 3 || y < 3 || x >= W - 3 || y >= H - 3) c = BEDROCK;
        else c = open[y * W + x] ? EMPTY : DIRT;
      }

      auto rx_ = [&] { return B + (int)(rnd() % (W - 2 * B)); };
      auto ry_ = [&] { return B + (int)(rnd() % (H - 2 * B)); };
      for (int i = 0; i < 45; ++i) blob(rx_(), ry_(), 3 + rnd() % 6, DIRT, STONE);
      for (int i = 0; i < 30 + depth * 4; ++i) blob(rx_(), ry_(), 1 + rnd() % 2, DIRT, GOLD_ORE);
      for (int i = 0; i < 10; ++i) blob(rx_(), ry_(), 3 + rnd() % 4, DIRT, SAND);
      for (int i = 0; i < 3; ++i) blob(rx_(), ry_(), 2 + rnd() % 2, DIRT, POWDER);
      for (int i = 0; i < 8; ++i) blob(rx_(), ry_(), 4 + rnd() % 4, EMPTY, WATER);
      for (int i = 0; i < 2; ++i) blob(rx_(), ry_(), 3 + rnd() % 2, EMPTY, OIL);
      if (depth >= 2) {
        for (int i = 0; i < 2; ++i) blob(rx_(), ry_(), 3, EMPTY, ACID);
        for (int i = 0, placed = 0; i < 40 && placed < depth + 1; ++i) {
          int rx = rnd() % 4, ry = rnd() % 4;
          if (on_path[ry][rx]) continue;
          blob(B + rx * RW + (int)(rnd() % RW), B + ry * RH + RH / 2 + (int)(rnd() % (RH / 2)), 4 + rnd() % 3, EMPTY, LAVA);
          ++placed;
        }
      }
      for (int i = 0; i < 12; ++i) {
        int x = rx_(), y = ry_();
        if (get(x, y) != EMPTY) continue;
        int len = 8 + rnd() % 7;
        for (int k = 0; k < len; ++k) for (int t = 0; t < 2; ++t)
          if (get(x + k, y + t) == EMPTY && x + k < W - B) m[(y + t) * W + x + k] = WOOD;
      }
      for (int i = 0; i < 15; ++i) {
        int x = rx_(), y = ry_();
        while (y < H - B && get(x, y + 1) == EMPTY) ++y;
        if (get(x, y) != EMPTY || get(x, y + 1) != DIRT) continue;
        int len = 3 + rnd() % 5;
        for (int k = 0; k < len && get(x, y - k) == EMPTY; ++k) m[(y - k) * W + x] = PLANT;
      }
      for (ipt l : ledges) if (inner(l.x, l.y) && get(l.x, l.y) != BEDROCK) m[l.y * W + l.x] = STONE;

      for (int i = 0; i < 200; ++i) step();
      pending.clear();
      fired.clear();

      auto place = [&](ipt room, int bw, int bh, fan::vec2& feet) {
        ipt f;
        if (!find_floor(room.x, room.y, bw, bh, RW / 2 - bw / 2, f)) {
          int x0 = B + room.x * RW + RW / 2 - bw / 2, y0 = B + room.y * RH + RH / 2;
          for (int y = y0 - bh; y < y0; ++y) for (int x = x0; x < x0 + bw; ++x) m[y * W + x] = EMPTY;
          f = { x0, y0 };
        }
        for (int x = f.x - 1; x <= f.x + bw; ++x) if (inner(x, f.y)) m[f.y * W + x] = STONE;
        feet = fan::vec2((f.x + bw * 0.5f) * CELL, (float)f.y * CELL);
      };
      place(path.front(), 4, 6, out.spawn);
      place(path.back(), 5, 7, out.door);
      out.torches.push_back(out.spawn + fan::vec2(-14, 0));
      out.torches.push_back(out.door + fan::vec2(14, 0));

      for (std::size_t i = 1; i < path.size(); ++i) {
        for (int k = 0; k < 1 + (depth > 2 ? 1 : 0) + (depth > 4 ? 1 : 0); ++k) {
          ipt f;
          if (find_floor(path[i].x, path[i].y, 4, 2, rnd() % 76, f)) {
            out.snakes.push_back(fan::vec2((f.x + 2.f) * CELL, f.y * CELL - 3.f));
          }
        }
        ipt f;
        if (i >= 2 && (int)(rnd() % 3) < (depth >= 2 ? 2 : 1) && find_floor(path[i].x, path[i].y, 3, 4, rnd() % 76, f)) {
          out.brutes.push_back(fan::vec2((f.x + 1.5f) * CELL, f.y * CELL - 7.f));
        }
        if (depth >= 2 && out.giants.empty() && i >= path.size() / 2 && find_floor(path[i].x, path[i].y, 5, 6, rnd() % 75, f)) {
          out.giants.push_back(fan::vec2((f.x + 2.5f) * CELL, f.y * CELL - 11.f));
        }
        for (int k = 0; k < 1 + (depth > 1 ? 1 : 0); ++k) {
          if (find_ceiling(path[i].x, path[i].y, rnd() % 77, f)) out.bats.push_back(fan::vec2((f.x + 0.5f) * CELL, f.y * CELL + 3.f));
        }
      }
      for (std::size_t i = 0; i < path.size(); ++i) {
        for (int k = 0; k < 2 + (depth > 3 ? 1 : 0); ++k) {
          ipt f;
          if (find_floor(path[i].x, path[i].y, 2, 3, rnd() % 76, f)) {
            out.pots.push_back(fan::vec2((f.x + 1.f) * CELL, f.y * CELL - POT_H * 0.5f));
          }
        }
      }
    }
  };

  // axis-aligned box (center, size in px) against solid cells
  inline bool box_hits(const world_t& w, float cx, float cy, float bw, float bh) {
    int x0 = (int)std::floor((cx - bw * 0.5f) / CELL), x1 = (int)std::floor((cx + bw * 0.5f - 0.01f) / CELL);
    int y0 = (int)std::floor((cy - bh * 0.5f) / CELL), y1 = (int)std::floor((cy + bh * 0.5f - 0.01f) / CELL);
    for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) if (w.solid(x, y)) return true;
    return false;
  }

  //------------------------------------------------------------ network data
  enum msg_e : std::uint8_t { M_HELLO = 1, M_PSTATE, M_ACTION, M_WELCOME, M_WORLD, M_CHUNKS, M_SNAP };
  enum act_e : std::uint8_t { A_DIG, A_SPRAY, A_BOMB, A_ROPE, A_STOMP, A_EXIT, A_COLLECT, A_BREAK };

  struct pnet_t {
    float x = 0, y = 0;
    std::uint16_t gold = 0;
    std::uint8_t used = 0, alive = 1, hp = 4, facing = 1, frame = 0, whip = 0;
    char name[16] = {};
  };
  struct act_t {
    std::uint8_t type = 0, mat = 0;
    std::uint16_t target = 0;
    float x = 0, y = 0, vx = 0, vy = 0;
  };
  struct bomb_view_t { float x, y; std::uint8_t blink; };
  struct snake_view_t { std::uint16_t id; float x, y; std::uint8_t facing, frame, kind; }; // brute frame: bit 0 step, bit 1 angry
  struct pot_view_t { std::uint16_t id; float x, y; };
  struct rock_view_t { float x, y; std::uint8_t held; };

  using wbuf_t = fan::network::packet_writer_t;
  using rbuf_t = fan::network::packet_reader_t;
  inline void sanitize(std::uint8_t* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) if (p[i] >= MAT_COUNT) p[i] = EMPTY;
  }

  //------------------------------------------------------------ game
  struct player_t {
    fan::vec2 pos = 0, vel = 0;
    bool grounded = false, climbing = false, alive = true, facing = true;
    int hp = 4, bombs = 4, ropes = 4, gold = 0, frame = 0;
    float invuln = 0, anim = 0, coyote = 0, jump_buf = 0, dig_cd = 0, whip_t = 0, whip_cd = 0;
    bool whip_hit = false;
  };
  // kind 0 snake, 1 brute (takes two hits, charges players it sees)
  struct snake_t {
    std::uint16_t id; fan::vec2 pos; float vy = 0, anim = 0; int dir = 1; bool alive = true;
    std::uint8_t kind = 0; int hp = 1; float stun = 0, angry_t = 0;
    bool thrower = false, holding = false; float throw_cd = 0, turn_t = 0, flash = 0; int burst = 0; // throwers carry a boulder and dig a new one after each throw
  };
  enum { K_SNAKE, K_BRUTE, K_BAT, K_GIANT };
  inline fan::vec2 enemy_box(int kind) { return kind == K_GIANT ? fan::vec2(16, 22) : kind == K_BRUTE ? fan::vec2(10, 14) : kind == K_BAT ? fan::vec2(10, 6) : fan::vec2(12, 6); }
  struct bomb_t { fan::vec2 pos, vel; float t = 2.6f; };
  struct rock_t { fan::vec2 pos, vel; bool bullet = false; float life = 2.f; }; // thrown boulder or a giant's stone bullet
  struct pot_t { std::uint16_t id; fan::vec2 pos; float vy = 0; bool alive = true; };

  struct game_t {
    fan::graphics::engine_t& engine;
    world_t w;

    // assets
    fan::graphics::image_t img_player[MAX_PLAYERS][delve_assets::frame_count][2];
    fan::graphics::image_t img_snake[2][2], img_bomb[2], img_door, img_torch[2], img_whip[2][2], img_pot, img_brute[4][2], img_boulder, img_bat[3][2], img_giant[4][2];

    // render objects
    fan::graphics::pixel_canvas_t canvas;
    fan::graphics::sprite_t door_spr;
    std::array<fan::graphics::sprite_t, MAX_PLAYERS> player_spr;
    std::array<fan::graphics::sprite_t, MAX_PLAYERS> whip_spr;
    std::array<fan::graphics::light_t, MAX_PLAYERS> player_light;
    std::array<fan::graphics::sprite_t, 32> bomb_spr;
    std::array<fan::graphics::sprite_t, 48> snake_spr, pot_spr;
    std::array<fan::graphics::sprite_t, 64> rock_spr;
    std::array<fan::graphics::sprite_t, 2> torch_spr;
    std::array<fan::graphics::light_t, 2> torch_light;
    std::array<fan::graphics::light_t, 8> flash_light;
    std::array<float, 8> flash_t{};
    std::vector<std::uint32_t> bg = std::vector<std::uint32_t>(TW * TH, 0);
    std::vector<std::uint8_t> drawn = std::vector<std::uint8_t>(W * H, 0xff), dirty = std::vector<std::uint8_t>(W * H, 1);
    int flash_next = 0;
    float shake = 0, anim_time = 0;

    // state
    enum { MODE_LOBBY, MODE_HOST, MODE_CLIENT } mode = MODE_LOBBY;
    bool listening = false, show_help = true;
    int my_id = 0, depth = 1, wand_sel = 0;
    std::uint32_t level_id = 0;
    player_t me;
    std::array<pnet_t, MAX_PLAYERS> players{};
    std::array<fan::vec2, MAX_PLAYERS> disp{};
    fan::vec2 door_pos = 0, spawn_pos = 0;
    std::vector<fan::vec2> torches;
    std::vector<snake_t> snakes;
    std::vector<bomb_t> bombs;
    std::vector<bomb_view_t> bomb_views;
    std::vector<snake_view_t> snake_views;
    std::vector<pot_t> pots;
    std::vector<pot_view_t> pot_views;
    std::vector<rock_t> rocks;
    std::vector<rock_view_t> rock_views;
    std::vector<std::uint16_t> stomped, broken; // ids hit here, hidden until the host confirms
    std::vector<expl_t> net_expl;
    std::uint16_t next_snake_id = 1, next_pot_id = 1;
    float step_acc = 0, net_acc = 0, spray_acc = 0, all_dead_t = 0, banner_t = 0;
    std::string banner;
    bool headless = false;
    float view_h = VIEW_H;
    float log_t = 0, script_t = 0;
    bool script_bomb = false;
    int script_whip = 0, script_pot = 0, script_brute = 0, script_giant = 0;

    template <typename... args_t> void log(const char* fmt, args_t... args) {
      if (!headless) return;
      char line[512];
      std::snprintf(line, sizeof(line), fmt, args...);
      std::cerr << line << std::endl; // import std has no stderr macro
    }

    // lobby + net
    std::string name_in = "Explorer", ip_in = "127.0.0.1", port_in = "7777", status;
    fan::event::task_t net_task;
    struct peer_t { fan::network::tcp_t* tcp; int id; };
    std::vector<peer_t> peers;
    fan::network::tcp_t* server = nullptr;
    std::vector<std::uint8_t> sent = std::vector<std::uint8_t>(W * H, EMPTY);

    static fan::color rgb(std::uint32_t c, float a = 1.f) {
      return fan::color(((c >> 16) & 255) / 255.f, ((c >> 8) & 255) / 255.f, (c & 255) / 255.f, a);
    }
    static fan::graphics::text_palette_t palette(std::uint32_t cloth) {
      std::uint32_t shade = ((((cloth >> 16) & 255) * 7 / 10) << 16) | ((((cloth >> 8) & 255) * 7 / 10) << 8) | ((cloth & 255) * 7 / 10);
      return {
        {'k', rgb(0x1a1018)}, {'s', rgb(0xf0c090)}, {'e', rgb(0x101010)}, {'h', rgb(0xb07030)}, {'H', rgb(0x5a3010)},
        {'c', rgb(cloth)}, {'C', rgb(shade)}, {'p', rgb(0x3a3050)}, {'b', rgb(0x40281a)}, {'w', rgb(0xffffff)},
        {'x', rgb(0x101010)}, {'g', rgb(0x4caf3c)}, {'G', rgb(0x2e7a24)}, {'r', rgb(0xe03030)}, {'f', rgb(0xc89040)},
        {'y', rgb(0xffe040)}, {'o', rgb(0xff8020)}, {'t', rgb(0x6a4020)}, {'S', rgb(0x8a8a96)}, {'d', rgb(0x5a5a66)},
        {'D', rgb(0x0c0808)}, {'u', rgb(0xb5653a)}, {'U', rgb(0x7a3a22)}, {'l', rgb(0xe8a070)},
        {'n', rgb(0x8c3a1e)}, {'m', rgb(0xd9a578)}, {'M', rgb(0xa87048)}, {'F', rgb(0x8a8478)}, {'v', rgb(0x55504a)}, {'P', rgb(0x6a4a8a)},
      };
    }
    static fan::graphics::image_t make_img(const char* const* rows, int iw, int ih, std::uint32_t cloth, bool flip) {
      return fan::graphics::image_from_text(std::span<const char* const>(rows, ih), palette(cloth), flip, iw, 3); // Scale2x three times: 8x sharper sprites
    }

    game_t(fan::graphics::engine_t& e) : engine(e) {
      using namespace delve_assets;
      for (int p = 0; p < MAX_PLAYERS; ++p)
        for (int f = 0; f < frame_count; ++f)
          for (int fl = 0; fl < 2; ++fl)
            img_player[p][f][fl] = make_img(player[f], player_w, player_h, player_colors[p], fl == 1);
      for (int f = 0; f < 2; ++f) {
        for (int fl = 0; fl < 2; ++fl) img_snake[f][fl] = make_img(snake[f], snake_w, snake_h, 0, fl == 1);
        for (int fl = 0; fl < 2; ++fl) img_whip[f][fl] = make_img(whip[f], whip_w, whip_h, 0, fl == 1);
        img_bomb[f] = make_img(bomb[f], bomb_w, bomb_h, 0, false);
        img_torch[f] = make_img(torch[f], torch_w, torch_h, 0, false);
      }
      img_door = make_img(door, door_w, door_h, 0, false);
      img_pot = make_img(pot, pot_w, pot_h, 0, false);
      img_boulder = make_img(boulder, boulder_w, boulder_h, 0, false);
      for (int f = 0; f < 4; ++f) for (int fl = 0; fl < 2; ++fl) img_giant[f][fl] = make_img(giant[f], giant_w, giant_h, 0, fl == 1);
      for (int f = 0; f < 3; ++f) for (int fl = 0; fl < 2; ++fl) img_bat[f][fl] = make_img(bat[f], bat_w, bat_h, 0, fl == 1);
      for (int f = 0; f < 4; ++f) for (int fl = 0; fl < 2; ++fl) img_brute[f][fl] = make_img(brute[f], brute_w, brute_h, 0, fl == 1);

      // cave back wall at texel resolution: soft blotches, fine grain and a few cracks, darker deeper down
      for (int y = 0; y < TH; ++y) for (int x = 0; x < TW; ++x) {
        float n = 0.55f + (hash2(x / 9, y / 9) & 255) / 255.f * 0.16f + (hash2(x / 3, y / 3) & 255) / 255.f * 0.08f
          + (hash2(x, y) & 15) / 15.f * 0.05f - (float)y / TH * 0.2f;
        if ((hash2(x / 2 + y / 7, y / 2) % 97) == 0) n *= 0.6f;
        std::uint8_t r = (std::uint8_t)(58 * n), g = (std::uint8_t)(42 * n), b = (std::uint8_t)(36 * n);
        bg[y * TW + x] = (r << 16) | (g << 8) | b;
      }

      canvas.open(fan::vec2ui(TW, TH), fan::vec3(W * CELL * 0.5f, H * CELL * 0.5f, 0), fan::vec2(W * CELL * 0.5f, H * CELL * 0.5f));
      door_spr = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 1), .size = fan::vec2(8, 12), .image = img_door } };
      for (int i = 0; i < 2; ++i) {
        torch_spr[i] = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 1), .size = fan::vec2(2, 4), .image = img_torch[0] } };
        torch_light[i] = fan::graphics::light_t{ { .position = fan::vec3(0, 0, 0), .size = fan::vec2(90), .color = fan::color(1.f, 0.6f, 0.25f, 1.f) } };
      }
      for (auto& s : snake_spr) { s = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 2), .size = fan::vec2(8, 4), .image = img_snake[0][0] } }; s.set_dynamic(); s.set_visible(false); }
      for (auto& s : rock_spr) { s = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 3), .size = fan::vec2(3.5f), .image = img_boulder } }; s.set_dynamic(); s.set_visible(false); }
      for (auto& s : pot_spr) { s = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 2), .size = fan::vec2(POT_W, POT_H) * 0.5f, .image = img_pot } }; s.set_dynamic(); s.set_visible(false); }
      for (auto& s : bomb_spr) { s = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 3), .size = fan::vec2(4, 4), .image = img_bomb[0] } }; s.set_dynamic(); s.set_visible(false); }
      for (int i = 0; i < MAX_PLAYERS; ++i) {
        player_spr[i] = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 4), .size = fan::vec2(8, 8), .image = img_player[i][0][0] } };
        player_spr[i].set_dynamic();
        whip_spr[i] = fan::graphics::sprite_t{ { .position = fan::vec3(0, 0, 5), .size = fan::vec2(8, 4), .image = img_whip[0][0] } };
        whip_spr[i].set_dynamic();
        whip_spr[i].set_visible(false);
        player_spr[i].set_visible(false);
        player_light[i] = fan::graphics::light_t{ { .position = fan::vec3(0, 0, 0), .size = fan::vec2(0), .color = fan::color(1.f, 0.85f, 0.6f, 1.f) } };
        player_light[i].set_dynamic();
      }
      for (auto& l : flash_light) l = fan::graphics::light_t{ { .position = fan::vec3(0, 0, 0), .size = fan::vec2(0), .color = fan::color(1.f, 0.7f, 0.3f, 1.f) } }, l.set_dynamic();
      set_world_visible(false);

      engine.set_window_name("Cavern Delve");
      engine.get_lighting().set_target(fan::vec3(0.6f), 0.01f);
    }

    void set_world_visible(bool v) {
      canvas.sprite.set_visible(v);
      door_spr.set_visible(v);
      for (auto& t : torch_spr) t.set_visible(v);
    }

    //---------------------------------------------------------- level handling
    void apply_level(bool reset_gold) {
      me = player_t{ .gold = reset_gold ? 0 : me.gold };
      me.pos = spawn_pos - fan::vec2(0, PH * 0.5f + 0.1f);
      stomped.clear();
      broken.clear();
      std::fill(drawn.begin(), drawn.end(), 0xff);
      door_spr.set_position(fan::vec3(door_pos.x, door_pos.y - 12, 1));
      for (std::size_t i = 0; i < torch_spr.size(); ++i) {
        fan::vec2 t = i < torches.size() ? torches[i] : fan::vec2(-100, -100);
        torch_spr[i].set_position(fan::vec3(t.x, t.y - 10, 1));
        torch_light[i].set_position(fan::vec3(t.x, t.y - 14, 0));
      }
      for (int i = 0; i < MAX_PLAYERS; ++i) disp[i] = me.pos;
      banner = "Depth " + std::to_string(depth);
      banner_t = 2.f;
      set_world_visible(true);
    }

    void host_new_level(bool reset) {
      depth = reset ? 1 : depth + 1;
      std::uint32_t seed = (std::uint32_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ (level_id * 2654435761u);
      gen_out_t g;
      w.generate(seed, depth, g);
      spawn_pos = g.spawn;
      door_pos = g.door;
      torches = g.torches;
      snakes.clear();
      bombs.clear();
      pots.clear();
      rocks.clear();
      for (auto& p : g.snakes) snakes.push_back({ next_snake_id++, p });
      for (auto& p : g.giants) snakes.push_back({ .id = next_snake_id++, .pos = p, .kind = K_GIANT, .hp = 6 });
      for (auto& p : g.bats) snakes.push_back({ .id = next_snake_id++, .pos = p, .kind = K_BAT });
      for (auto& p : g.brutes) { bool t = w.rnd() % 5 < 2; snakes.push_back({ .id = next_snake_id++, .pos = p, .kind = K_BRUTE, .hp = 2, .thrower = t, .holding = t }); }
      for (auto& p : g.pots) pots.push_back({ next_pot_id++, p });
      ++level_id;
      all_dead_t = 0;
      apply_level(reset);
      sent = w.m;
      auto msg = make_world(reset);
      for (auto& p : peers) p.tcp->write(msg);
    }

    std::vector<char> make_world(bool reset) {
      wbuf_t b;
      b.put(M_WORLD);
      b.put(level_id);
      b.put((std::uint8_t)depth);
      b.put((std::uint8_t)reset);
      b.put(spawn_pos.x); b.put(spawn_pos.y);
      b.put(door_pos.x); b.put(door_pos.y);
      b.put((std::uint8_t)torches.size());
      for (auto& t : torches) { b.put(t.x); b.put(t.y); }
      b.put_rle(w.m.data(), w.m.size());
      return std::move(b.data);
    }

    //---------------------------------------------------------- host actions
    int alloc_player() {
      for (int i = 1; i < MAX_PLAYERS; ++i) {
        if (!players[i].used) {
          players[i] = pnet_t{};
          players[i].used = 1;
          return i;
        }
      }
      return -1;
    }

    void host_apply(int pid, const act_t& a) {
      int cx = (int)std::floor(a.x / CELL), cy = (int)std::floor(a.y / CELL);
      switch (a.type) {
      case A_DIG: w.dig(cx, cy); break;
      case A_SPRAY: if (a.mat < MAT_COUNT && a.mat != BEDROCK && a.mat != EMPTY) w.spray(a.mat, cx, cy); break;
      case A_BOMB: if (bombs.size() < bomb_spr.size()) bombs.push_back({ fan::vec2(a.x, a.y), fan::vec2(a.vx, a.vy) }); break;
      case A_ROPE: w.rope(cx, cy); break;
      case A_STOMP:
        for (auto& s : snakes) {
          if (s.id != a.target) continue;
          if (--s.hp <= 0) s.alive = false;
          else { if (s.kind == K_BRUTE) s.stun = 0.6f; s.angry_t = 3.f; }
        }
        break;
      case A_EXIT: if (all_dead_t == 0) host_new_level(false); break;
      case A_COLLECT: if (world_t::inside(cx, cy) && w.m[cy * W + cx] == GOLD) w.m[cy * W + cx] = EMPTY; break;
      case A_BREAK: for (auto& p : pots) if (p.id == a.target && p.alive) break_pot(p); break;
      }
      (void)pid;
    }

    void do_action(const act_t& a) {
      if (mode == MODE_HOST) host_apply(my_id, a);
      else if (server) {
        wbuf_t b;
        b.put(M_ACTION);
        b.put(a);
        server->write(b.data);
      }
    }

    //---------------------------------------------------------- host simulation
    void step_bombs(float dt) {
      for (std::size_t i = 0; i < bombs.size();) {
        bomb_t& b = bombs[i];
        int ccx = (int)(b.pos.x / CELL), ccy = (int)(b.pos.y / CELL);
        bool wet = info[w.get(ccx, ccy)].kind == K_LIQUID;
        b.vel.y = std::min(b.vel.y + G * (wet ? 0.3f : 1.f) * dt, wet ? 80.f : 640.f);
        float nx = b.pos.x + b.vel.x * dt;
        if (box_hits(w, nx, b.pos.y, 6, 6)) b.vel.x *= -0.4f; else b.pos.x = nx;
        float ny = b.pos.y + b.vel.y * dt;
        if (box_hits(w, b.pos.x, ny, 6, 6)) {
          if (b.vel.y > 0) b.vel.x *= 0.7f;
          b.vel.y = std::abs(b.vel.y) < 40.f ? 0.f : b.vel.y * -0.35f;
        }
        else b.pos.y = ny;
        b.t -= dt;
        if (b.t <= 0) {
          w.explode((int)(b.pos.x / CELL), (int)(b.pos.y / CELL), BOMB_R);
          bombs.erase(bombs.begin() + i);
          continue;
        }
        ++i;
      }
    }

    // a pot shatters into gold, a snake or dust, with a puff of smoke
    void break_pot(pot_t& p) {
      p.alive = false;
      int cx = (int)std::floor(p.pos.x / CELL), cy = (int)std::floor(p.pos.y / CELL);
      std::uint32_t roll = w.rnd() % 10;
      auto scatter = [&](std::uint8_t mat, int n) {
        for (int tries = 0; n > 0 && tries < n * 6; ++tries) {
          int x = cx + (int)(w.rnd() % 5) - 2, y = cy + (int)(w.rnd() % 4) - 2;
          if (!world_t::inner(x, y)) continue;
          std::uint8_t& c = w.m[y * W + x];
          if (c == EMPTY || info[c].kind == K_GAS) { c = mat; --n; }
        }
      };
      if (roll < 5) scatter(GOLD, 12);
      else if (roll < 8) snakes.push_back({ next_snake_id++, p.pos + fan::vec2(0, POT_H * 0.5f - 3.f), 0, 0, (w.rnd() & 1) ? 1 : -1 });
      else scatter(SAND, 4);
      scatter(SMOKE, 4);
    }

    void step_pots(float dt) {
      for (auto& p : pots) {
        if (!p.alive) continue;
        p.vy = std::min(p.vy + G * dt, 500.f);
        float ny = p.pos.y + p.vy * dt;
        if (box_hits(w, p.pos.x, ny, POT_W - 1.f, POT_H)) p.vy = 0;
        else p.pos.y = ny;
        std::uint8_t c = w.get((int)std::floor(p.pos.x / CELL), (int)std::floor((p.pos.y + POT_H * 0.5f - 1.f) / CELL));
        if (c == LAVA || c == ACID || c == FIRE) break_pot(p);
        if (p.pos.y > H * CELL) p.alive = false;
      }
      std::erase_if(pots, [](const pot_t& p) { return !p.alive; });
    }

    // true when nothing solid lies on the row between two x positions
    bool clear_row(float x0, float x1, float y) const {
      int a = (int)std::floor(std::min(x0, x1) / CELL), b = (int)std::floor(std::max(x0, x1) / CELL), cy = (int)std::floor(y / CELL);
      for (int x = a; x <= b; ++x) if (w.solid(x, cy)) return false;
      return true;
    }

    // a thrower rips a boulder out of the ground under its feet, leaving a hole
    bool take_boulder(snake_t& s) {
      // ground in front first, then behind, then right under it
      for (float off : { s.dir * 12.f, s.dir * -12.f, 0.f }) {
        int cx = (int)std::floor((s.pos.x + off) / CELL), cy = (int)std::floor((s.pos.y + 8.f) / CELL);
        std::vector<int> cells;
        for (int y = cy; y <= cy + 1; ++y) for (int x = cx - 1; x <= cx + 1; ++x) {
          if (!world_t::inner(x, y)) continue;
          std::uint8_t c = w.m[y * W + x];
          if (c == DIRT || c == STONE || c == SAND || c == POWDER) cells.push_back(y * W + x);
        }
        if (cells.size() < 4) continue;
        for (int i : cells) w.m[i] = EMPTY;
        s.throw_cd = 0.7f;
        return true;
      }
      s.throw_cd = 1.f;
      return false;
    }

    void throw_boulder(snake_t& s) {
      // aim at the nearest seen player with a ballistic arc
      float best = 1e9f; fan::vec2 tgt = s.pos + fan::vec2(s.dir * 60.f, 0);
      for (auto& p : players) {
        if (!p.used || !p.alive) continue;
        float d = std::abs(p.x - s.pos.x);
        if (d < best) { best = d; tgt = fan::vec2(p.x, p.y); }
      }
      fan::vec2 from = s.pos + fan::vec2(0, -11.f);
      float vx = std::clamp((tgt.x - from.x) * 1.8f, -220.f, 220.f);
      if (std::abs(vx) < 60.f) vx = s.dir * 60.f;
      float t = std::abs((tgt.x - from.x) / vx);
      float vy = std::clamp((tgt.y - from.y) / std::max(t, 0.1f) - 0.5f * G * t, -420.f, 100.f);
      rocks.push_back({ from, fan::vec2(vx, vy) });
      s.holding = false;
      s.throw_cd = 1.4f;
    }

    void step_rocks(float dt) {
      for (std::size_t i = 0; i < rocks.size();) {
        rock_t& r = rocks[i];
        if (r.bullet) {
          // stone bullets fly almost straight and chew through what they hit
          r.life -= dt;
          r.vel.y += 150.f * dt;
          bool hit = r.life <= 0;
          for (int sub = 0; sub < 2 && !hit; ++sub) {
            r.pos += r.vel * (dt * 0.5f);
            int cx = (int)std::floor(r.pos.x / CELL), cy = (int)std::floor(r.pos.y / CELL);
            if (!w.solid(cx, cy) && info[w.get(cx, cy)].kind != K_POWDER) continue;
            hit = true;
            smash(cx, cy, false);
            for (int o = 0; o < 4; ++o) if (w.one_in(2)) smash(cx + (o == 0) - (o == 1), cy + (o == 2) - (o == 3), true);
          }
          for (auto& p : pots) if (p.alive && std::abs(p.pos.x - r.pos.x) < 5.f && std::abs(p.pos.y - r.pos.y) < 6.f) { break_pot(p); hit = true; }
          if (hit || r.pos.y > H * CELL) rocks.erase(rocks.begin() + i); else ++i;
          continue;
        }
        r.vel.y = std::min(r.vel.y + G * dt, 640.f);
        r.pos += r.vel * dt;
        bool hit = box_hits(w, r.pos.x, r.pos.y, 6, 6) || r.pos.y > H * CELL;
        for (auto& p : pots) if (p.alive && std::abs(p.pos.x - r.pos.x) < 7.f && std::abs(p.pos.y - r.pos.y) < 8.f) { break_pot(p); hit = true; }
        if (!hit) { ++i; continue; }
        // shatters into rubble
        int cx = (int)std::floor(r.pos.x / CELL), cy = (int)std::floor(r.pos.y / CELL);
        for (int n = 0, tries = 0; n < 5 && tries < 30; ++tries) {
          int x = cx + (int)(w.rnd() % 5) - 2, y = cy + (int)(w.rnd() % 5) - 3;
          if (!world_t::inner(x, y)) continue;
          std::uint8_t& c = w.m[y * W + x];
          if (c == EMPTY || info[c].kind == K_GAS) { c = SAND; ++n; }
        }
        rocks.erase(rocks.begin() + i);
      }
    }

    // asleep under the ceiling until a player is near, then it flaps after the nearest one
    void step_bat(snake_t& s, fan::vec2 box, float dt) {
      std::uint8_t c = w.get((int)(s.pos.x / CELL), (int)(s.pos.y / CELL));
      if (c == LAVA || c == ACID || c == FIRE || info[c].kind == K_LIQUID) { s.alive = false; return; }
      fan::vec2 tgt = s.pos; float best = 1e9f;
      for (auto& p : players) {
        if (!p.used || !p.alive) continue;
        fan::vec2 d = fan::vec2(p.x, p.y) - s.pos;
        float l = d.x * d.x + d.y * d.y;
        if (l < best) { best = l; tgt = fan::vec2(p.x, p.y); }
      }
      if (s.angry_t <= 0) { // hanging
        if (best < 75.f * 75.f && tgt.y > s.pos.y) s.angry_t = 1.f;
        return;
      }
      fan::vec2 d = tgt - s.pos;
      float l = std::sqrt(d.x * d.x + d.y * d.y);
      fan::vec2 v = l > 1.f ? d * (52.f / l) : fan::vec2(0);
      v.y += std::sin(s.anim * 9.f) * 40.f;
      if (v.x != 0) s.dir = v.x > 0 ? 1 : -1;
      float nx = s.pos.x + v.x * dt, ny = s.pos.y + v.y * dt;
      if (!box_hits(w, nx, s.pos.y, box.x, box.y)) s.pos.x = nx;
      if (!box_hits(w, s.pos.x, ny, box.x, box.y)) s.pos.y = ny;
    }

    // breaks a cell the way digging does; bedrock stays
    bool smash(int x, int y, bool rubble) {
      if (!world_t::inner(x, y)) return false;
      std::uint8_t& c = w.m[y * W + x];
      if (c == BEDROCK || c == EMPTY || info[c].kind == K_GAS || info[c].kind == K_LIQUID) return false;
      if (c == GOLD_ORE) c = GOLD;
      else c = rubble && w.one_in(3) ? SAND : EMPTY;
      return true;
    }

    // slow, walks through walls, sprays stone bullets in bursts at players in range
    void step_giant(snake_t& s, fan::vec2 box, float dt) {
      s.vy = std::min(s.vy + G * dt, 500.f);
      float ny = s.pos.y + s.vy * dt;
      bool grounded = false;
      if (box_hits(w, s.pos.x, ny, box.x, box.y)) { grounded = s.vy > 0; s.vy = 0; }
      else s.pos.y = ny;
      s.throw_cd = std::max(0.f, s.throw_cd - dt);
      s.turn_t = std::max(0.f, s.turn_t - dt);
      s.flash = std::max(0.f, s.flash - dt);
      s.angry_t = std::max(0.f, s.angry_t - dt);
      fan::vec2 tgt; float best = 150.f * 150.f; bool seen = false;
      for (auto& p : players) {
        if (!p.used || !p.alive) continue;
        fan::vec2 d = fan::vec2(p.x, p.y) - s.pos;
        float l = d.x * d.x + d.y * d.y;
        if (l < best) { best = l; tgt = fan::vec2(p.x, p.y); seen = true; }
      }
      if (seen) { s.angry_t = 1.5f; s.dir = tgt.x > s.pos.x ? 1 : -1; }
      fan::vec2 muzzle = s.pos + fan::vec2(s.dir * 12.f, 0.5f); // barrel rows 13-14 of the art
      if (s.angry_t > 0 && seen && s.throw_cd <= 0 && rocks.size() < rock_spr.size()) {
        if (s.burst == 0) s.burst = 10;
        fan::vec2 d = tgt - muzzle;
        float l = std::max(1.f, std::sqrt(d.x * d.x + d.y * d.y));
        float spread = ((int)(w.rnd() % 21) - 10) * 0.006f;
        fan::vec2 dir = d / l;
        dir = fan::vec2(dir.x - dir.y * spread, dir.y + dir.x * spread);
        rocks.push_back({ muzzle, dir * 260.f, true, 1.2f });
        s.flash = 0.06f;
        s.throw_cd = --s.burst > 0 ? 0.11f : 1.6f;
      }
      float speed = s.angry_t > 0 ? 10.f : 16.f;
      if (grounded || box_hits(w, s.pos.x, s.pos.y + 1, box.x, box.y)) {
        float nx = s.pos.x + s.dir * speed * dt;
        int fx = (int)std::floor((s.pos.x + s.dir * (box.x * 0.5f + 1.f)) / CELL);
        bool ground_ahead = w.solid(fx, (int)std::floor((s.pos.y + box.y * 0.5f + 1.f) / CELL));
        if (box_hits(w, nx, s.pos.y, box.x, box.y)) {
          // smash the wall in front, everything above its feet
          bool any = false;
          int y0 = (int)std::floor((s.pos.y - box.y * 0.5f) / CELL), y1 = (int)std::floor((s.pos.y + box.y * 0.5f - 1.f) / CELL);
          for (int y = y0; y <= y1; ++y) any |= smash(fx, y, true);
          if (!any && s.turn_t <= 0) { s.dir = -s.dir; s.turn_t = 0.6f; }
        }
        else if (!ground_ahead && s.angry_t <= 0 && s.turn_t <= 0) { s.dir = -s.dir; s.turn_t = 0.6f; }
        else if (ground_ahead) s.pos.x = nx;
      }
      std::uint8_t c = w.get((int)(s.pos.x / CELL), (int)(s.pos.y / CELL));
      if (c == LAVA || c == ACID || s.pos.y > H * CELL) s.alive = false;
    }

    void step_snakes(float dt) {
      for (auto& s : snakes) {
        if (!s.alive) continue;
        fan::vec2 box = enemy_box(s.kind);
        s.anim += dt;
        if (s.kind == K_BAT) { step_bat(s, box, dt); continue; }
        if (s.kind == K_GIANT) { step_giant(s, box, dt); continue; }
        s.vy = std::min(s.vy + G * dt, 500.f);
        float ny = s.pos.y + s.vy * dt;
        bool grounded = false;
        if (box_hits(w, s.pos.x, ny, box.x, box.y)) { grounded = s.vy > 0; s.vy = 0; }
        else s.pos.y = ny;
        float speed = 22.f;
        s.turn_t = std::max(0.f, s.turn_t - dt);
        if (s.kind == K_BRUTE) {
          s.stun = std::max(0.f, s.stun - dt);
          s.angry_t = std::max(0.f, s.angry_t - dt);
          for (auto& p : players) {
            if (!p.used || !p.alive) continue;
            float dx = p.x - s.pos.x;
            if (std::abs(dx) > 90.f || std::abs(p.y - s.pos.y) > 16.f || !clear_row(s.pos.x, p.x, s.pos.y - 4.f)) continue;
            s.angry_t = 1.2f;
            s.dir = dx > 0 ? 1 : -1;
          }
          speed = s.stun > 0 ? 0.f : s.angry_t > 0 ? 78.f : 24.f;
          if (s.thrower) {
            s.throw_cd = std::max(0.f, s.throw_cd - dt);
            if (!s.holding && s.throw_cd <= 0 && s.stun <= 0) s.holding = take_boulder(s);
            if (s.holding && s.angry_t > 0 && s.throw_cd <= 0 && s.stun <= 0 && rocks.size() < rock_spr.size()) throw_boulder(s);
            if (s.angry_t > 0 && s.holding) speed = 0; // keeps its distance while it has a boulder, charges without one
          }
        }
        if (speed > 0 && (grounded || box_hits(w, s.pos.x, s.pos.y + 1, box.x, box.y))) {
          float nx = s.pos.x + s.dir * speed * dt;
          bool ground_ahead = w.solid((int)std::floor((s.pos.x + s.dir * (box.x * 0.5f + 1.f)) / CELL), (int)std::floor((s.pos.y + box.y * 0.5f + 1.f) / CELL));
          bool blocked = box_hits(w, nx, s.pos.y, box.x, box.y) || !ground_ahead;
          if (!blocked) s.pos.x = nx;
          else if (s.angry_t <= 0 && s.turn_t <= 0) { s.dir = -s.dir; s.turn_t = 0.4f; } // pause between turns: no flicker in tight spots; an angry brute waits at the edge
        }
        std::uint8_t c = w.get((int)(s.pos.x / CELL), (int)(s.pos.y / CELL));
        if (c == LAVA || c == ACID || c == FIRE || s.pos.y > H * CELL) s.alive = false;
      }
      std::erase_if(snakes, [](const snake_t& s) { return !s.alive; });
    }

    //---------------------------------------------------------- local player
    bool key(int a, int b = -1) { return fan::window::is_key_down(a) || (b >= 0 && fan::window::is_key_down(b)); }

    void hurt(int n, fan::vec2 push = 0) {
      if (!me.alive || me.invuln > 0) return;
      me.hp -= n;
      me.invuln = 1.f;
      me.vel += push;
      me.vel.y = std::min(me.vel.y, -150.f);
      shake = std::max(shake, 0.15f);
      if (me.hp <= 0) { me.hp = 0; me.alive = false; me.climbing = false; }
    }

    void on_explode(const expl_t& e) {
      fan::vec2 c((e.x + 0.5f) * CELL, (e.y + 0.5f) * CELL);
      float R = (float)e.r * CELL;
      fan::vec2 d = me.pos - c;
      float dist = std::sqrt(d.x * d.x + d.y * d.y);
      if (dist < R + 8.f) {
        fan::vec2 dir = dist > 0.1f ? d / dist : fan::vec2(0, -1);
        hurt(dist < R * 0.55f ? 3 : (e.r >= 6 ? 2 : 1), dir * 280.f);
      }
      shake = std::max(shake, e.r >= 6 ? 0.35f : 0.15f);
      auto& l = flash_light[flash_next];
      flash_t[flash_next] = 0.35f;
      flash_next = (flash_next + 1) % (int)flash_light.size();
      l.set_position(fan::vec3(c.x, c.y, 0));
      l.set_size(fan::vec2(R * 4.f));
    }

    void move_player(float dx, float dy) {
      int n = (int)std::ceil(std::abs(dx));
      for (int i = 0; i < n; ++i) {
        float s = dx / n, nx = me.pos.x + s;
        if (!box_hits(w, nx, me.pos.y, PW, PH)) me.pos.x = nx;
        else if (me.grounded && !box_hits(w, nx, me.pos.y - CELL, PW, PH)) { me.pos.x = nx; me.pos.y -= CELL; }
        else { me.vel.x = 0; break; }
      }
      n = (int)std::ceil(std::abs(dy));
      for (int i = 0; i < n; ++i) {
        float s = dy / n, ny = me.pos.y + s;
        if (!box_hits(w, me.pos.x, ny, PW, PH)) { me.pos.y = ny; continue; }
        if (s > 0 && me.vel.y > 560.f) hurt(me.vel.y > 630.f ? 2 : 1);
        me.vel.y = 0;
        break;
      }
      me.grounded = box_hits(w, me.pos.x, me.pos.y + 0.6f, PW, PH);
    }

    void player_step(float dt) {
      if (me.invuln > 0) me.invuln -= dt;
      if (me.dig_cd > 0) me.dig_cd -= dt;
      if (me.whip_cd > 0) me.whip_cd -= dt;
      if (me.whip_t > 0) me.whip_t -= dt;
      if (!me.alive) me.whip_t = 0;
      if (me.jump_buf > 0) me.jump_buf -= dt;
      if (box_hits(w, me.pos.x, me.pos.y, PW, PH)) { // buried by falling sand: climb out
        for (int k = 1; k <= 12; ++k) if (!box_hits(w, me.pos.x, me.pos.y - k, PW, PH)) { me.pos.y -= k; break; }
      }
      int ccx = (int)std::floor(me.pos.x / CELL), ccy = (int)std::floor(me.pos.y / CELL);
      bool wet = info[w.get(ccx, ccy)].kind == K_LIQUID;
      if (!me.alive) {
        me.vel.x *= 0.9f;
        me.vel.y = std::min(me.vel.y + G * (wet ? 0.3f : 1.f) * dt, wet ? 70.f : 640.f);
        move_player(me.vel.x * dt, me.vel.y * dt);
        return;
      }
      bool gui_keys = gui::want_io();
      float ix = gui_keys ? 0.f : (float)key(fan::key_d, fan::key_right) - (float)key(fan::key_a, fan::key_left);
      bool up = !gui_keys && key(fan::key_w, fan::key_up), down = !gui_keys && key(fan::key_s, fan::key_down);
      bool run = !gui_keys && key(fan::key_left_shift);
      bool jump_held = !gui_keys && key(fan::key_space);
      bool on_rope = w.get(ccx, ccy) == ROPE || w.get(ccx, (int)std::floor((me.pos.y - 5) / CELL)) == ROPE;
      if (on_rope && (up || down)) me.climbing = true;
      if (!on_rope) me.climbing = false;
      me.coyote = me.grounded ? 0.08f : me.coyote - dt;

      float speed = (run ? 150.f : 90.f) * (wet ? 0.6f : 1.f);
      float acc = (me.grounded ? 1400.f : 800.f) * dt;
      float target = ix * speed;
      me.vel.x = me.vel.x < target ? std::min(me.vel.x + acc, target) : std::max(me.vel.x - acc, target);
      if (me.climbing) {
        me.vel.x = ix * 40.f;
        me.vel.y = ((float)down - (float)up) * 75.f;
        if (me.jump_buf > 0) { me.climbing = false; me.jump_buf = 0; me.vel.y = -JUMP * 0.8f; }
      }
      else {
        float g = wet ? G * 0.3f : (me.vel.y < 0 && !jump_held ? G * 1.8f : G);
        me.vel.y = std::min(me.vel.y + g * dt, wet ? 70.f : 640.f);
        if (me.jump_buf > 0 && (me.grounded || me.coyote > 0)) { me.vel.y = -JUMP; me.jump_buf = 0; me.coyote = 0; }
        else if (me.jump_buf > 0 && wet) { me.vel.y = -170.f; me.jump_buf = 0; }
      }
      if (ix != 0) me.facing = ix > 0;
      move_player(me.vel.x * dt, me.vel.y * dt);

      // touch: gold, hazards
      int x0 = (int)std::floor((me.pos.x - PW * 0.5f - 1) / CELL), x1 = (int)std::floor((me.pos.x + PW * 0.5f + 1) / CELL);
      int y0 = (int)std::floor((me.pos.y - PH * 0.5f - 1) / CELL), y1 = (int)std::floor((me.pos.y + PH * 0.5f + 1) / CELL);
      bool hazard = false;
      for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
        std::uint8_t c = w.get(x, y);
        if (c == GOLD) {
          me.gold += 5;
          w.m[y * W + x] = EMPTY;
          act_t a; a.type = A_COLLECT; a.x = (x + 0.5f) * CELL; a.y = (y + 0.5f) * CELL;
          do_action(a);
        }
        else if (c == LAVA || c == ACID || c == FIRE) hazard = true;
      }
      if (hazard) hurt(1);
      if (me.pos.y > H * CELL) { me.hp = 0; me.alive = false; }

      // snakes
      for (auto& s : snake_views) {
        if (std::find(stomped.begin(), stomped.end(), s.id) != stomped.end()) continue;
        fan::vec2 box = enemy_box(s.kind);
        if (std::abs(me.pos.x - s.x) < (PW + box.x) * 0.5f && std::abs(me.pos.y - s.y) < (PH + box.y) * 0.5f) {
          if (me.vel.y > 40.f && me.pos.y + PH * 0.5f < s.y - box.y * 0.5f + 5.f) {
            me.vel.y = -220.f;
            if (s.kind == K_SNAKE || s.kind == K_BAT) stomped.push_back(s.id); // a brute takes two hits, it stays visible
            act_t a; a.type = A_STOMP; a.target = s.id;
            do_action(a);
          }
          else hurt(1, fan::vec2((me.pos.x < s.x ? -1.f : 1.f) * (s.kind == K_BRUTE || s.kind == K_GIANT ? 260.f : 160.f), s.kind == K_SNAKE || s.kind == K_BAT ? 0.f : -120.f));
        }
      }

      // thrown boulders
      for (auto& rv : rock_views) {
        float rs = rv.held == 2 ? 2.f : 6.f;
        if (rv.held == 1 || std::abs(me.pos.x - rv.x) > (PW + rs) * 0.5f || std::abs(me.pos.y - rv.y) > (PH + rs) * 0.5f) continue;
        hurt(1, fan::vec2(me.pos.x < rv.x ? -200.f : 200.f, -100.f));
      }

      // whip: the lash hits snakes in front once, as it snaps forward
      if (me.whip_t > 0 && me.whip_t <= WHIP_LASH && !me.whip_hit) {
        me.whip_hit = true;
        float f = me.facing ? 1.f : -1.f;
        for (auto& sv : snake_views) {
          float dx = (sv.x - me.pos.x) * f;
          if (dx < -4.f || dx > 26.f || std::abs(sv.y - me.pos.y) > 11.f) continue;
          if (std::find(stomped.begin(), stomped.end(), sv.id) != stomped.end()) continue;
          if (sv.kind == K_SNAKE || sv.kind == K_BAT) stomped.push_back(sv.id);
          act_t a; a.type = A_STOMP; a.target = sv.id;
          do_action(a);
        }
        for (auto& pv : pot_views) {
          float dx = (pv.x - me.pos.x) * f;
          if (dx < -4.f || dx > 26.f || std::abs(pv.y - me.pos.y) > 12.f) continue;
          if (std::find(broken.begin(), broken.end(), pv.id) != broken.end()) continue;
          broken.push_back(pv.id);
          act_t a; a.type = A_BREAK; a.target = pv.id;
          do_action(a);
        }
      }

      // animation
      me.anim += dt;
      if (me.climbing) me.frame = delve_assets::frame_climb;
      else if (!me.grounded) me.frame = delve_assets::frame_jump;
      else if (std::abs(me.vel.x) > 10.f) me.frame = ((int)(me.anim / 0.12f) & 1) ? delve_assets::frame_walk1 : delve_assets::frame_walk2;
      else me.frame = delve_assets::frame_idle;
    }

    void player_input(float dt) {
      if (fan::window::is_key_clicked(fan::key_f1)) show_help = !show_help;
      if (!me.alive) return;
      bool gui_mouse = gui::want_io();
      if (!gui_mouse && fan::window::is_key_clicked(fan::key_space)) me.jump_buf = 0.12f;
      for (int i = 0; i < 10; ++i) if (fan::window::is_key_clicked(i == 9 ? fan::key_0 : fan::key_1 + i)) wand_sel = i;
      bool ctrl = key(fan::key_left_control, fan::key_right_control);
      if (fan::window::is_mouse_clicked(fan::mouse_scroll_up)) { if (ctrl) view_h = std::max(VIEW_MIN, view_h / 1.15f); else wand_sel = (wand_sel + 9) % 10; }
      if (fan::window::is_mouse_clicked(fan::mouse_scroll_down)) { if (ctrl) view_h = std::min(VIEW_MAX, view_h * 1.15f); else wand_sel = (wand_sel + 1) % 10; }

      if (!gui_mouse && fan::window::is_key_clicked(fan::key_q) && me.bombs > 0) {
        --me.bombs;
        act_t a; a.type = A_BOMB;
        float f = me.facing ? 1.f : -1.f;
        a.x = me.pos.x + f * 6; a.y = me.pos.y - 4;
        bool drop = key(fan::key_s, fan::key_down);
        a.vx = drop ? 0.f : f * 260.f + me.vel.x * 0.5f;
        a.vy = drop ? 0.f : -180.f;
        do_action(a);
      }
      if (!gui_mouse && fan::window::is_key_clicked(fan::key_f) && me.whip_cd <= 0) {
        me.whip_t = WHIP_TIME;
        me.whip_cd = WHIP_COOLDOWN;
        me.whip_hit = false;
      }
      if (!gui_mouse && fan::window::is_key_clicked(fan::key_e) && me.ropes > 0) {
        --me.ropes;
        act_t a; a.type = A_ROPE; a.x = me.pos.x; a.y = me.pos.y;
        do_action(a);
      }
      bool at_door = std::abs(me.pos.x - door_pos.x) < 10.f && std::abs(me.pos.y - (door_pos.y - 10.f)) < 14.f;
      if (!gui_mouse && at_door && (fan::window::is_key_clicked(fan::key_w) || fan::window::is_key_clicked(fan::key_up))) {
        act_t a; a.type = A_EXIT;
        do_action(a);
      }

      fan::vec2 mp = engine.get_mouse_position(engine.orthographic_render_view);
      if (!gui_mouse && fan::window::is_mouse_down(fan::mouse_left) && me.dig_cd <= 0) {
        fan::vec2 d = mp - me.pos;
        float dl = std::sqrt(d.x * d.x + d.y * d.y);
        // like the sandbox game: cast a grid ray from the player toward the mouse and dig the first solid cell on it
        fan::vec2 hit = mp;
        bool found = false;
        if (dl > 0.5f) {
          fan::vec2 end = me.pos + d * (std::min(dl, 28.f) / dl);
          for (const fan::vec2i& cell : fan::graphics::algorithm::grid_raycast({ me.pos, end }, fan::vec2(CELL))) {
            std::uint8_t c = w.get(cell.x, cell.y);
            if (c == EMPTY || info[c].kind == K_GAS || info[c].kind == K_LIQUID || c == GOLD) continue;
            found = c != BEDROCK;
            hit = fan::vec2((cell.x + 0.5f) * CELL, (cell.y + 0.5f) * CELL);
            break;
          }
        }
        bool on_pot = false;
        for (auto& pv : pot_views) on_pot |= dl <= 28.f && std::abs(mp.x - pv.x) <= POT_W * 0.5f + 1.f && std::abs(mp.y - pv.y) <= POT_H * 0.5f + 1.f;
        if (found || on_pot) {
          me.dig_cd = 0.12f;
          act_t a; a.type = A_DIG; a.x = hit.x; a.y = hit.y;
          for (auto& pv : pot_views) {
            if (std::abs(mp.x - pv.x) > POT_W * 0.5f + 1.f || std::abs(mp.y - pv.y) > POT_H * 0.5f + 1.f) continue;
            if (std::find(broken.begin(), broken.end(), pv.id) != broken.end()) continue;
            broken.push_back(pv.id);
            a.type = A_BREAK; a.target = pv.id;
            break;
          }
          if (a.type == A_DIG) w.dig((int)std::floor(hit.x / CELL), (int)std::floor(hit.y / CELL));
          do_action(a);
        }
      }
      spray_acc += dt;
      if (!gui_mouse && fan::window::is_mouse_down(fan::mouse_right) && spray_acc >= NET_RATE) {
        spray_acc = 0;
        act_t a; a.type = A_SPRAY; a.mat = wand[wand_sel]; a.x = mp.x; a.y = mp.y;
        do_action(a);
      }
      spray_acc = std::min(spray_acc, NET_RATE);
    }

    void sync_self() {
      pnet_t& p = players[my_id];
      p.used = 1;
      p.x = me.pos.x; p.y = me.pos.y;
      p.alive = me.alive; p.hp = (std::uint8_t)me.hp; p.gold = (std::uint16_t)std::min(me.gold, 65535);
      p.facing = me.facing; p.frame = (std::uint8_t)(me.alive ? me.frame : delve_assets::frame_dead);
      p.whip = (std::uint8_t)(me.whip_t <= 0 ? 0 : me.whip_t > WHIP_LASH ? 1 : 2);
      std::snprintf(p.name, sizeof(p.name), "%s", name_in.c_str());
    }

    //---------------------------------------------------------- networking
    std::vector<char> make_snap() {
      wbuf_t b;
      b.put(M_SNAP);
      std::uint8_t n = 0;
      for (auto& p : players) n += p.used;
      b.put(n);
      for (int i = 0; i < MAX_PLAYERS; ++i) if (players[i].used) { b.put((std::uint8_t)i); b.put(players[i]); }
      b.put((std::uint8_t)bombs.size());
      for (auto& bo : bombs) b.put(bomb_view_t{ bo.pos.x, bo.pos.y, (std::uint8_t)(std::fmod(bo.t, 0.3f) < 0.15f) });
      b.put((std::uint8_t)std::min<std::size_t>(snakes.size(), snake_spr.size()));
      for (std::size_t i = 0; i < snakes.size() && i < snake_spr.size(); ++i) {
        auto& s = snakes[i];
        b.put(view_of(s));
      }
      b.put((std::uint8_t)std::min<std::size_t>(pots.size(), pot_spr.size()));
      for (std::size_t i = 0; i < pots.size() && i < pot_spr.size(); ++i) b.put(pot_view_t{ pots[i].id, pots[i].pos.x, pots[i].pos.y });
      std::size_t nr = std::min(rock_views.size(), rock_spr.size());
      b.put((std::uint8_t)nr);
      for (std::size_t i = 0; i < nr; ++i) b.put(rock_views[i]);
      std::uint8_t ne = (std::uint8_t)std::min<std::size_t>(net_expl.size(), 255);
      b.put(ne);
      for (int i = 0; i < ne; ++i) { b.put((std::int16_t)net_expl[i].x); b.put((std::int16_t)net_expl[i].y); b.put((std::uint8_t)net_expl[i].r); }
      net_expl.clear();
      return std::move(b.data);
    }

    std::vector<char> make_chunks() {
      wbuf_t b;
      b.put(M_CHUNKS);
      std::size_t count_at = b.data.size();
      b.put((std::uint16_t)0);
      std::uint16_t count = 0;
      std::uint8_t tmp[CHUNK * CHUNK];
      for (int cy = 0; cy < CHH; ++cy) for (int cx = 0; cx < CHW; ++cx) {
        bool diff = false;
        for (int r = 0; r < CHUNK && !diff; ++r) {
          int o = (cy * CHUNK + r) * W + cx * CHUNK;
          diff = std::memcmp(&w.m[o], &sent[o], CHUNK) != 0;
        }
        if (!diff) continue;
        for (int r = 0; r < CHUNK; ++r) {
          int o = (cy * CHUNK + r) * W + cx * CHUNK;
          std::memcpy(&tmp[r * CHUNK], &w.m[o], CHUNK);
          std::memcpy(&sent[o], &w.m[o], CHUNK);
        }
        b.put((std::uint8_t)cx);
        b.put((std::uint8_t)cy);
        b.put_rle(tmp, sizeof(tmp));
        ++count;
      }
      std::memcpy(&b.data[count_at], &count, sizeof(count));
      if (!count) b.data.clear();
      return std::move(b.data);
    }

    void host_on_message(int id, const std::vector<char>& d) {
      rbuf_t r(d);
      std::uint8_t t = r.get<std::uint8_t>();
      if (t == M_HELLO) {
        char nm[16] = {};
        for (char& c : nm) c = r.get<char>();
        nm[15] = 0;
        if (r.ok) std::memcpy(players[id].name, nm, sizeof(nm));
      }
      else if (t == M_PSTATE) {
        pnet_t p = r.get<pnet_t>();
        if (r.ok) { p.used = 1; p.name[15] = 0; players[id] = p; }
      }
      else if (t == M_ACTION) {
        act_t a = r.get<act_t>();
        if (r.ok) host_apply(id, a);
      }
    }

    void client_on_message(const std::vector<char>& d) {
      rbuf_t r(d);
      std::uint8_t t = r.get<std::uint8_t>();
      if (t == M_WELCOME) {
        my_id = std::min<int>(r.get<std::uint8_t>(), MAX_PLAYERS - 1);
      }
      else if (t == M_WORLD) {
        level_id = r.get<std::uint32_t>();
        depth = r.get<std::uint8_t>();
        bool reset = r.get<std::uint8_t>() != 0;
        spawn_pos.x = r.get<float>(); spawn_pos.y = r.get<float>();
        door_pos.x = r.get<float>(); door_pos.y = r.get<float>();
        torches.resize(r.get<std::uint8_t>());
        for (auto& tp : torches) { tp.x = r.get<float>(); tp.y = r.get<float>(); }
        if (r.get_rle(w.m.data(), w.m.size())) { sanitize(w.m.data(), w.m.size()); apply_level(reset); }
      }
      else if (t == M_CHUNKS) {
        std::uint16_t n = r.get<std::uint16_t>();
        std::uint8_t tmp[CHUNK * CHUNK];
        for (int i = 0; i < n && r.ok; ++i) {
          int cx = r.get<std::uint8_t>(), cy = r.get<std::uint8_t>();
          if (!r.get_rle(tmp, sizeof(tmp)) || cx >= CHW || cy >= CHH) break;
          sanitize(tmp, sizeof(tmp));
          for (int row = 0; row < CHUNK; ++row) std::memcpy(&w.m[(cy * CHUNK + row) * W + cx * CHUNK], &tmp[row * CHUNK], CHUNK);
        }
      }
      else if (t == M_SNAP) {
        for (int i = 0; i < MAX_PLAYERS; ++i) if (i != my_id) players[i].used = 0;
        int n = r.get<std::uint8_t>();
        for (int i = 0; i < n && r.ok; ++i) {
          int id = r.get<std::uint8_t>();
          pnet_t p = r.get<pnet_t>();
          if (!r.ok || id >= MAX_PLAYERS || id == my_id) continue;
          p.name[15] = 0;
          if (!players[id].used) disp[id] = fan::vec2(p.x, p.y);
          players[id] = p;
        }
        bomb_views.resize(r.get<std::uint8_t>());
        for (auto& b : bomb_views) b = r.get<bomb_view_t>();
        snake_views.resize(r.get<std::uint8_t>());
        for (auto& s : snake_views) s = r.get<snake_view_t>();
        pot_views.resize(r.get<std::uint8_t>());
        for (auto& p : pot_views) p = r.get<pot_view_t>();
        rock_views.resize(r.get<std::uint8_t>());
        for (auto& v : rock_views) v = r.get<rock_view_t>();
        int ne = r.get<std::uint8_t>();
        for (int i = 0; i < ne && r.ok; ++i) {
          expl_t e;
          e.x = r.get<std::int16_t>(); e.y = r.get<std::int16_t>(); e.r = r.get<std::uint8_t>();
          if (r.ok) { log("client: explosion at %d %d r %d", e.x, e.y, e.r); on_explode(e); }
        }
        if (!r.ok) { bomb_views.clear(); snake_views.clear(); pot_views.clear(); rock_views.clear(); }
      }
    }

    fan::event::task_t host_listen(std::uint16_t port) {
      try {
        co_await fan::network::tcp_server_listen({ .port = port }, [this](fan::network::tcp_t& c) -> fan::event::task_t {
          int id = alloc_player();
          if (id < 0) co_return;
          peers.push_back({ &c, id });
          log("host: peer %d joined", id);
          {
            wbuf_t b;
            b.put(M_WELCOME);
            b.put((std::uint8_t)id);
            c.write(b.data);
            c.write(make_world(false));
          }
          banner = "A player joined";
          banner_t = 2.f;
          try {
            co_await c.read_messages([this, id](const fan::network::buffer_t& m) { host_on_message(id, m); });
          }
          catch (...) {}
          std::erase_if(peers, [id](const peer_t& p) { return p.id == id; });
          players[id].used = 0;
          banner = "A player left";
          banner_t = 2.f;
        });
      }
      catch (const std::exception& e) {
        status = std::string("Hosting failed: ") + e.what();
        log("host: %s", status.c_str());
      }
    }

    fan::event::task_t client_run(std::string ip, std::uint16_t port) {
      status = "Connecting to " + ip + "...";
      try {
        fan::network::tcp_t c;
        co_await c.connect(ip, port);
        server = &c;
        log("client: connected");
        mode = MODE_CLIENT;
        status.clear();
        {
          wbuf_t b;
          b.put(M_HELLO);
          char nm[16] = {};
          std::snprintf(nm, sizeof(nm), "%s", name_in.c_str());
          for (char ch : nm) b.put(ch);
          c.write(b.data);
        }
        co_await c.read_messages([this](const fan::network::buffer_t& m) {
          static int cnt[16] = {};
          if (cnt[m[0] & 15]++ < 2) log("client: msg %d size %d", m[0] & 15, (int)m.size());
          client_on_message(m);
        });
        server = nullptr;
        status = "Disconnected from host";
      }
      catch (const std::exception& e) {
        server = nullptr;
        status = std::string("Connection failed: ") + e.what();
        log("client: %s", status.c_str());
      }
      server = nullptr;
      to_lobby();
    }

    void to_lobby() {
      mode = MODE_LOBBY;
      players = {};
      bomb_views.clear();
      snake_views.clear();
      set_world_visible(false);
      for (auto& s : player_spr) s.set_visible(false);
      for (auto& s : whip_spr) s.set_visible(false);
      for (auto& s : bomb_spr) s.set_visible(false);
      for (auto& s : snake_spr) s.set_visible(false);
      for (auto& s : pot_spr) s.set_visible(false);
      for (auto& s : rock_spr) s.set_visible(false);
      for (auto& l : player_light) l.set_size(fan::vec2(0));
    }

    void start_host(bool listen) {
      mode = MODE_HOST;
      my_id = 0;
      players = {};
      status.clear();
      host_new_level(true);
      if (listen) {
        int port = std::atoi(port_in.c_str());
        net_task = host_listen((std::uint16_t)(port > 0 && port < 65536 ? port : 7777));
      }
    }

    //---------------------------------------------------------- per frame
    void frame() {
      float dt = std::min((float)engine.get_delta_time(), 0.05f);
      anim_time += dt;
      if (mode == MODE_LOBBY) { draw_lobby(); return; }

      player_input(dt);
      step_acc += dt;
      int steps = 0;
      while (step_acc >= STEP && steps < 4) {
        step_acc -= STEP;
        ++steps;
        if (mode == MODE_HOST) {
          w.step();
          step_bombs(STEP);
          step_snakes(STEP);
          step_pots(STEP);
          step_rocks(STEP);
          build_host_views();
        }
        player_step(STEP);
      }
      if (steps == 4) step_acc = 0;
      sync_self();

      if (mode == MODE_HOST) {
        for (auto& e : w.fired) {
          on_explode(e);
          fan::vec2 c((e.x + 0.5f) * CELL, (e.y + 0.5f) * CELL);
          for (auto& s : snakes) {
            fan::vec2 d = s.pos - c;
            if (d.x * d.x + d.y * d.y < (e.r + 2.f) * CELL * (e.r + 2.f) * CELL) s.alive = false;
          }
          for (auto& p : pots) {
            fan::vec2 d = p.pos - c;
            if (p.alive && d.x * d.x + d.y * d.y < (e.r + 2.f) * CELL * (e.r + 2.f) * CELL) break_pot(p);
          }
          if (!peers.empty()) net_expl.push_back(e);
        }
        w.fired.clear();
        bool any = false, someone = false;
        for (auto& p : players) if (p.used) { someone = true; any |= p.alive != 0; }
        if (someone && !any) {
          if (all_dead_t == 0) { banner = "Everyone is dead - back to depth 1"; banner_t = 3.f; }
          all_dead_t += dt;
          if (all_dead_t > 3.f) host_new_level(true);
        }
      }

      net_acc += dt;
      if (net_acc >= NET_RATE) {
        net_acc = 0;
        if (mode == MODE_HOST && !peers.empty()) {
          auto chunks = make_chunks();
          auto snap = make_snap();
          for (auto& p : peers) {
            if (!chunks.empty()) p.tcp->write(chunks);
            p.tcp->write(snap);
          }
        }
        else if (mode == MODE_CLIENT && server) {
          wbuf_t b;
          b.put(M_PSTATE);
          b.put(players[my_id]);
          server->write(b.data);
        }
      }

      render(dt);
      draw_hud();
      if (headless) headless_tick(dt);
    }

    // headless runs print their state, and a headless host throws one bomb to test explosion sync
    void headless_tick(float dt) {
      script_t += dt;
      if (mode == MODE_HOST && script_whip == 0 && script_t > 1.5f) {
        script_whip = 1;
        snakes.push_back({ next_snake_id++, me.pos + fan::vec2(me.facing ? 14.f : -14.f, 4.f) });
        me.whip_t = WHIP_TIME; me.whip_cd = WHIP_COOLDOWN; me.whip_hit = false;
        log("host: test whip, snakes before %d", (int)snakes.size());
      }
      if (mode == MODE_HOST && script_whip == 1 && script_t > 2.f) {
        script_whip = 2;
        log("host: snakes after whip %d", (int)snakes.size());
      }
      if (mode == MODE_HOST && script_pot == 0 && script_t > 2.5f && !pots.empty()) {
        script_pot = 1;
        log("host: test pot break, pots before %d", (int)pots.size());
        act_t a; a.type = A_BREAK; a.target = pots.front().id;
        do_action(a);
        log("host: pots left %d, snakes %d", (int)std::count_if(pots.begin(), pots.end(), [](const pot_t& p) { return p.alive; }), (int)snakes.size());
      }
      if (mode == MODE_HOST && script_brute == 0 && script_t > 3.5f) {
        script_brute = 1;
        snakes.push_back({ .id = next_snake_id++, .pos = me.pos + fan::vec2(me.facing ? 50.f : -50.f, 0), .kind = K_BRUTE, .hp = 2, .thrower = true, .holding = true });
      }
      if (mode == MODE_HOST && script_brute == 1 && script_t > 4.f) {
        script_brute = 2;
        for (auto& s : snakes) if (s.kind == K_BRUTE && s.id == next_snake_id - 1)
          log("host: test brute angry %d, dx %.0f dy %.0f, holding %d, rocks in air %d, bats awake %d", (int)(s.angry_t > 0), s.pos.x - me.pos.x, s.pos.y - me.pos.y, (int)s.holding, (int)rocks.size(), (int)std::count_if(snakes.begin(), snakes.end(), [](const snake_t& b) { return b.kind == K_BAT && b.angry_t > 0; }));
      }
      if (mode == MODE_HOST && script_giant == 0 && script_t > 4.5f) {
        script_giant = 1;
        snakes.push_back({ .id = next_snake_id++, .pos = me.pos + fan::vec2(me.facing ? 70.f : -70.f, -4.f), .kind = K_GIANT, .hp = 6 });
      }
      if (mode == MODE_HOST && script_giant == 1 && script_t > 5.5f) {
        script_giant = 2;
        int bullets = 0;
        for (auto& r : rocks) bullets += r.bullet;
        log("host: test giant, bullets in air %d, me hp %d", bullets, me.hp);
      }
      if (mode == MODE_HOST && !script_bomb && script_t > 3.f) {
        script_bomb = true;
        act_t a; a.type = A_BOMB; a.x = me.pos.x + 30.f; a.y = me.pos.y - 10.f;
        do_action(a);
        log("host: threw a test bomb");
      }
      log_t += dt;
      if (log_t < 2.f) return;
      log_t = 0;
      int seen = 0;
      for (auto& p : players) seen += p.used;
      std::uint32_t sum = 0;
      for (std::size_t i = 0; i < w.m.size(); ++i) sum = sum * 31u + w.m[i];
      log("%s id %d: level %u depth %d, players %d, peers %d, snakes %d, pots %d, bombs %d, me (%.0f, %.0f) %s hp %d, world hash %08x",
        mode == MODE_HOST ? "host" : "client", my_id, level_id, depth, seen, (int)peers.size(),
        (int)snake_views.size(), (int)pot_views.size(), (int)bomb_views.size(), me.pos.x, me.pos.y, me.alive ? "alive" : "dead", me.hp, sum);
    }

    static snake_view_t view_of(const snake_t& s) {
      bool angry = s.angry_t > 0;
      int step = (int)(s.anim / (angry ? 0.12f : 0.25f)) & 1;
      if (s.kind == K_GIANT) return { s.id, s.pos.x, s.pos.y, (std::uint8_t)(s.dir > 0), (std::uint8_t)(((int)(s.anim / 0.3f) & 1) | (s.flash > 0 ? 2 : 0)), s.kind };
      if (s.kind == K_BAT) return { s.id, s.pos.x, s.pos.y, (std::uint8_t)(s.dir > 0), (std::uint8_t)(angry ? 1 + ((int)(s.anim / 0.09f) & 1) : 0), s.kind };
      return { s.id, s.pos.x, s.pos.y, (std::uint8_t)(s.dir > 0), (std::uint8_t)(step | (angry ? 2 : 0)), s.kind };
    }

    void build_host_views() {
      bomb_views.clear();
      for (auto& b : bombs) bomb_views.push_back({ b.pos.x, b.pos.y, (std::uint8_t)(std::fmod(b.t, 0.3f) < 0.15f) });
      snake_views.clear();
      for (auto& s : snakes) snake_views.push_back(view_of(s));
      pot_views.clear();
      for (auto& p : pots) if (p.alive) pot_views.push_back({ p.id, p.pos.x, p.pos.y });
      rock_views.clear();
      for (auto& r : rocks) rock_views.push_back({ r.pos.x, r.pos.y, (std::uint8_t)(r.bullet ? 2 : 0) });
      for (auto& s : snakes) if (s.holding) rock_views.push_back({ s.pos.x, s.pos.y - 11.f, 1 });
    }

    static std::uint32_t shade(std::uint32_t c, float s) {
      auto ch = [&](int sh) { return (std::uint32_t)std::clamp(((c >> sh) & 255) * s, 0.f, 255.f) << sh; };
      return ch(16) | ch(8) | ch(0);
    }
    static std::uint32_t mix(std::uint32_t a, std::uint32_t b, float t) {
      auto ch = [&](int sh) { return (std::uint32_t)(((a >> sh) & 255) * (1.f - t) + ((b >> sh) & 255) * t) << sh; };
      return ch(16) | ch(8) | ch(0);
    }
    static bool animated(std::uint8_t c) {
      return info[c].kind == K_LIQUID || c == FIRE;
    }
    // neighbor that leaves this cell's face exposed (lit top, shaded underside)
    bool exposed(int x, int y) const {
      std::uint8_t k = info[w.get(x, y)].kind, n = w.get(x, y);
      return (k != K_STATIC && k != K_POWDER) || n == ROPE || n == GOLD;
    }

    // draws one cell as TQ x TQ texels
    void draw_cell(int cx, int cy) {
      std::uint8_t c = w.m[cy * W + cx];
      bool up = exposed(cx, cy - 1), dn = exposed(cx, cy + 1), lf = exposed(cx - 1, cy), rt = exposed(cx + 1, cy);
      bool surface = info[c].kind == K_LIQUID && (w.get(cx, cy - 1) == EMPTY || info[w.get(cx, cy - 1)].kind == K_GAS);
      std::uint32_t base = info[c].rgb;
      for (int ty = 0; ty < TQ; ++ty) {
        for (int tx = 0; tx < TQ; ++tx) {
          int px = cx * TQ + tx, py = cy * TQ + ty;
          std::uint32_t h = hash2(px, py), back = bg[py * TW + px], col;
          switch (c) {
          case EMPTY: col = back; break;
          case ROPE: col = (tx == 1 || tx == 2) ? shade(base, ((py + tx) & 3) == 0 ? 0.7f : 1.f) : back; break;
          case SMOKE: case STEAM: col = mix(back, base, 0.45f + (h & 15) / 15.f * 0.2f); break;
          case FIRE: {
            std::uint32_t r = hash2(px + (int)(anim_time * 24.f) * 7, py - (int)(anim_time * 30.f));
            col = (r & 3) == 0 ? 0xffe680 : (r & 3) == 1 ? 0xff4010 : 0xffa020;
            break;
          }
          case WATER: case OIL: case ACID: case LAVA: {
            float sp = c == LAVA ? 1.2f : 2.6f;
            float s = 0.88f + 0.12f * std::sin(anim_time * sp + px * 0.21f + std::sin(py * 0.17f + anim_time) * 1.5f);
            if (c == LAVA) s = 0.8f + 0.3f * std::sin(anim_time * sp + px * 0.13f + py * 0.19f) + ((h & 31) == 0 ? 0.3f : 0.f);
            if (surface && ty == 0) s *= 1.35f;
            col = shade(base, s);
            if (c == WATER) col = mix(back, col, 0.8f);
            break;
          }
          default: {
            bool powder = info[c].kind == K_POWDER;
            float s = powder ? 0.74f + (h & 31) / 31.f * 0.44f : 0.9f + (h & 15) / 15.f * 0.16f;
            std::uint32_t b = base;
            if (c == STONE) s *= 0.9f + (hash2(px / 3, py / 3) & 7) / 7.f * 0.18f;
            if (c == BEDROCK) s *= 0.85f + (hash2(px / 2, py / 3) & 7) / 7.f * 0.25f;
            if (c == WOOD) s *= ((py + (cx * 5) % 3) % 3 == 0) ? 0.78f : 1.f;
            if (c == PLANT && (h % 3) == 0) b = 0x66d65a;
            if (c == GOLD_ORE && (hash2(px / 2, py / 2) % 6) == 0) { b = 0xf2c230; s = 0.95f + (h & 7) / 7.f * 0.2f; }
            if (c == GOLD && (h & 7) == 0) { b = 0xfff4b0; s = 1.f; }
            if (!powder) {
              if (up && ty == 0) s *= 1.32f;
              if (dn && ty == TQ - 1) s *= 0.62f;
              if (lf && tx == 0) s *= 1.12f;
              if (rt && tx == TQ - 1) s *= 0.8f;
            }
            else if (up && ty == 0) s *= 1.15f;
            col = shade(b, s);
          }
          }
          canvas.set(px, py, col);
        }
      }
    }

    // color multiplier for a sprite whose center is inside a liquid: deeper water is bluer
    fan::color liquid_tint(fan::vec2 p) const {
      int cx = (int)std::floor(p.x / CELL), cy = (int)std::floor(p.y / CELL);
      std::uint8_t c = w.get(cx, cy);
      if (info[c].kind != K_LIQUID || c == LAVA) return fan::color(1, 1, 1, 1);
      int depth = 0;
      while (depth < 8 && w.get(cx, cy - 1 - depth) == c) ++depth;
      float k = 0.55f + depth * 0.05f;
      fan::color t = c == WATER ? fan::color(0.35f, 0.6f, 1.f, 1.f) : c == ACID ? fan::color(0.6f, 1.f, 0.45f, 1.f) : fan::color(0.5f, 0.42f, 0.32f, 1.f);
      return fan::color(1.f + (t.r - 1.f) * k, 1.f + (t.g - 1.f) * k, 1.f + (t.b - 1.f) * k, 1.f);
    }

    void render(float dt) {
      // redraw only changed cells (and their neighbors, whose edges depend on them) plus moving liquids and fire
      for (int i = 0; i < W * H; ++i) {
        if (w.m[i] == drawn[i]) continue;
        drawn[i] = w.m[i];
        int x = i % W, y = i / W;
        dirty[i] = 1;
        if (x > 0) dirty[i - 1] = 1;
        if (x < W - 1) dirty[i + 1] = 1;
        if (y > 0) dirty[i - W] = 1;
        if (y < H - 1) dirty[i + W] = 1;
      }
      for (int i = 0; i < W * H; ++i) {
        if (!dirty[i] && !animated(w.m[i])) continue;
        dirty[i] = 0;
        draw_cell(i % W, i / W);
      }
      canvas.upload();

      for (int i = 0; i < MAX_PLAYERS; ++i) {
        pnet_t& p = players[i];
        if (!p.used) { player_spr[i].set_visible(false); whip_spr[i].set_visible(false); player_light[i].set_size(fan::vec2(0)); continue; }
        fan::vec2 target(p.x, p.y);
        if (i == my_id) disp[i] = target;
        else disp[i] = disp[i] + (target - disp[i]) * std::min(1.f, dt * 15.f);
        bool blink = i == my_id && me.alive && me.invuln > 0 && ((int)(me.invuln * 12.f) & 1);
        player_spr[i].set_visible(!blink);
        player_spr[i].set_image(img_player[i][std::min<int>(p.frame, delve_assets::frame_count - 1)][p.facing ? 0 : 1]);
        player_spr[i].set_position(fan::vec3(disp[i].x, disp[i].y - 1.f, 4));
        player_spr[i].set_color(liquid_tint(disp[i]));
        player_light[i].set_position(fan::vec3(disp[i].x, disp[i].y, 0));
        if (p.whip && p.alive) {
          float f = p.facing ? 1.f : -1.f;
          fan::vec2 hand(disp[i].x + f * 4.f, disp[i].y - 1.f);
          fan::vec2 at = p.whip == 1 ? hand + fan::vec2(-f * 7.f, -5.f) : hand + fan::vec2(f * 8.f, 0.f);
          whip_spr[i].set_image(img_whip[p.whip == 1 ? 0 : 1][p.facing ? 0 : 1]);
          whip_spr[i].set_position(fan::vec3(at.x, at.y, 5));
          whip_spr[i].set_color(liquid_tint(disp[i]));
          whip_spr[i].set_visible(true);
        }
        else whip_spr[i].set_visible(false);
        player_light[i].set_size(fan::vec2(p.alive ? 130.f : 50.f));
      }
      for (std::size_t i = 0; i < bomb_spr.size(); ++i) {
        if (i >= bomb_views.size()) { bomb_spr[i].set_visible(false); continue; }
        bomb_spr[i].set_visible(true);
        bomb_spr[i].set_image(img_bomb[bomb_views[i].blink & 1]);
        bomb_spr[i].set_position(fan::vec3(bomb_views[i].x, bomb_views[i].y - 1.f, 3));
        bomb_spr[i].set_color(liquid_tint(fan::vec2(bomb_views[i].x, bomb_views[i].y)));
      }
      for (std::size_t i = 0; i < snake_spr.size(); ++i) {
        bool hidden = i >= snake_views.size() ||
          std::find(stomped.begin(), stomped.end(), snake_views[i].id) != stomped.end();
        if (hidden) { snake_spr[i].set_visible(false); continue; }
        auto& s = snake_views[i];
        snake_spr[i].set_visible(true);
        if (s.kind == K_BRUTE) { snake_spr[i].set_image(img_brute[s.frame & 3][s.facing ? 0 : 1]); snake_spr[i].set_size(fan::vec2(8, 8)); }
        else if (s.kind == K_GIANT) { snake_spr[i].set_image(img_giant[s.frame & 3][s.facing ? 0 : 1]); snake_spr[i].set_size(fan::vec2(12, 12)); }
        else if (s.kind == K_BAT) { snake_spr[i].set_image(img_bat[std::min<int>(s.frame, 2)][s.facing ? 0 : 1]); snake_spr[i].set_size(fan::vec2(8, 4)); }
        else { snake_spr[i].set_image(img_snake[s.frame & 1][s.facing ? 0 : 1]); snake_spr[i].set_size(fan::vec2(8, 4)); }
        snake_spr[i].set_position(fan::vec3(s.x, s.y - 1.f, 2));
        snake_spr[i].set_color(liquid_tint(fan::vec2(s.x, s.y)));
      }
      for (std::size_t i = 0; i < pot_spr.size(); ++i) {
        bool hidden = i >= pot_views.size() ||
          std::find(broken.begin(), broken.end(), pot_views[i].id) != broken.end();
        pot_spr[i].set_visible(!hidden);
        if (hidden) continue;
        pot_spr[i].set_position(fan::vec3(pot_views[i].x, pot_views[i].y, 2));
        pot_spr[i].set_color(liquid_tint(fan::vec2(pot_views[i].x, pot_views[i].y)));
      }
      for (std::size_t i = 0; i < rock_spr.size(); ++i) {
        if (i >= rock_views.size()) { rock_spr[i].set_visible(false); continue; }
        rock_spr[i].set_visible(true);
        rock_spr[i].set_position(fan::vec3(rock_views[i].x, rock_views[i].y, 3));
        rock_spr[i].set_size(fan::vec2(rock_views[i].held == 2 ? 1.25f : 3.5f));
        rock_spr[i].set_color(liquid_tint(fan::vec2(rock_views[i].x, rock_views[i].y)));
      }
      int tf = (int)(anim_time / 0.15f) & 1;
      for (auto& t : torch_spr) t.set_image(img_torch[tf]);
      for (std::size_t i = 0; i < flash_light.size(); ++i) {
        if (flash_t[i] <= 0) continue;
        flash_t[i] -= dt;
        if (flash_t[i] <= 0) flash_light[i].set_size(fan::vec2(0));
      }

      // camera: follow self, or a living teammate when dead
      fan::vec2 focus = me.pos;
      if (!me.alive) {
        for (int i = 0; i < MAX_PLAYERS; ++i) if (i != my_id && players[i].used && players[i].alive) { focus = disp[i]; break; }
      }
      // fixed world height on screen, width follows the window aspect, so any window size or DPI frames the same
      fan::vec2 ws = fan::window::get_size();
      fan::vec2 half(view_h * 0.5f * (ws.y > 0 ? ws.x / ws.y : 16.f / 9.f), view_h * 0.5f);
      focus.x = std::clamp(focus.x, half.x, std::max(half.x, W * CELL - half.x));
      focus.y = std::clamp(focus.y, half.y, std::max(half.y, H * CELL - half.y));
      if (shake > 0) {
        shake -= dt;
        focus += fan::vec2((float)(hash2((int)(anim_time * 997.f), 1) % 9) - 4.f, (float)(hash2(2, (int)(anim_time * 991.f)) % 9) - 4.f) * (shake * 4.f);
      }
      engine.camera_set_ortho(engine.orthographic_render_view.camera, fan::vec2(0, half.x * 2.f), fan::vec2(0, half.y * 2.f));
      engine.camera_set_zoom(engine.orthographic_render_view.camera, 1.f);
      engine.camera_set_center(engine.orthographic_render_view.camera, fan::vec3(focus.x, focus.y, 0));
    }

    //---------------------------------------------------------- gui
    void draw_lobby() {
      // sized by its contents and kept centered, so any font size or DPI fits
      gui::set_next_window_pos(fan::window::get_size() * 0.5f, gui::cond_none, fan::vec2(0.5f, 0.5f));
      gui::begin("Cavern Delve", nullptr, gui::window_flags_always_auto_resize | gui::window_flags_no_collapse |
        gui::window_flags_no_saved_settings | gui::window_flags_no_move);
      gui::text(fan::color(1.f, 0.8f, 0.3f, 1.f), "Dig for gold, reach the exit door, go deeper.");
      gui::separator();
      gui::text("Name");
      gui::set_next_item_width(gui::calc_text_size("W").x * 24.f);
      gui::input_text("##name", &name_in);
      gui::text("Host address (for Join)");
      gui::set_next_item_width(gui::calc_text_size("W").x * 24.f);
      gui::input_text("##ip", &ip_in);
      gui::text("Port");
      gui::set_next_item_width(gui::calc_text_size("W").x * 24.f);
      gui::input_text("##port", &port_in);
      gui::separator();
      if (gui::button("Play solo")) start_host(false);
      gui::same_line();
      if (gui::button("Host co-op")) start_host(true);
      gui::same_line();
      if (gui::button("Join")) {
        int port = std::atoi(port_in.c_str());
        net_task = client_run(ip_in, (std::uint16_t)(port > 0 && port < 65536 ? port : 7777));
      }
      if (!status.empty()) gui::text(fan::color(1.f, 0.5f, 0.4f, 1.f), status);
      gui::separator();
      draw_controls();
      gui::end();
    }

    void draw_controls() {
      gui::text("A/D move, Shift run, Space jump, W/S climb ropes");
      gui::text("Left mouse dig, Right mouse pour the selected element");
      gui::text("1-0 or wheel pick element, Ctrl+wheel zoom, Q bomb (S+Q drops it), E rope, F whip");
      gui::text("W at the door: next depth, F1 hide help");
    }

    void draw_hud() {
      gui::hud hud("##delve_hud");
      gui::text(fan::color(1.f, 0.85f, 0.35f, 1.f),
        "Depth " + std::to_string(depth) + "   Gold " + std::to_string(me.gold) +
        "   Bombs " + std::to_string(me.bombs) + "   Ropes " + std::to_string(me.ropes));
      std::string hearts;
      for (int i = 0; i < 4; ++i) hearts += i < me.hp ? "<3 " : "-- ";
      gui::text(me.alive ? fan::color(1.f, 0.35f, 0.35f, 1.f) : fan::color(0.6f, 0.6f, 0.6f, 1.f), me.alive ? "HP " + hearts : std::string("You died - watching your team"));
      std::string pal = "Pour: ";
      for (int i = 0; i < 10; ++i) {
        pal += i == wand_sel ? "[" : " ";
        pal += std::to_string((i + 1) % 10) + " " + info[wand[i]].name;
        pal += i == wand_sel ? "]" : " ";
      }
      gui::text(rgb(info[wand[wand_sel]].rgb), pal);
      if (mode == MODE_HOST && !peers.empty()) gui::text("Hosting, " + std::to_string(peers.size()) + " joined");
      for (int i = 0; i < MAX_PLAYERS; ++i) {
        if (!players[i].used) continue;
        std::string line = std::string(players[i].name) + "  gold " + std::to_string(players[i].gold) + (players[i].alive ? "  hp " + std::to_string(players[i].hp) : std::string("  dead"));
        gui::text(rgb(player_colors[i]), line);
      }
      if (banner_t > 0) {
        banner_t -= std::min((float)engine.get_delta_time(), 0.05f);
        gui::text(fan::color(1.f, 1.f, 0.7f, 1.f), banner);
      }
      if (!status.empty()) gui::text(fan::color(1.f, 0.5f, 0.4f, 1.f), status);
      if (show_help) draw_controls();
    }
  };
}

// optional arguments: solo | host [port] | join <ip> [port]
// --headless anywhere opens the window hidden and prints the game state instead
int main(int argc, char** argv) {
  std::vector<std::string> args;
  bool headless = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--headless") headless = true;
    else args.push_back(argv[i]);
  }
  fan::graphics::engine_t::properties_t props;
  if (headless) props.window_flags |= fan::window_t::flags::hidden;
  fan::graphics::engine_t engine{ props };
  {
    dv::game_t game(engine);
    game.headless = headless;
    argc = (int)args.size() + 1;
    auto arg = [&](int i) { return args[i - 1]; };
    std::string cmd = argc > 1 ? arg(1) : "";
    if (cmd == "solo") game.start_host(false);
    else if (cmd == "host") {
      if (argc > 2) game.port_in = arg(2);
      game.start_host(true);
    }
    else if (cmd == "join" && argc > 2) {
      game.ip_in = arg(2);
      if (argc > 3) game.port_in = arg(3);
      int port = std::atoi(game.port_in.c_str());
      game.net_task = game.client_run(game.ip_in, (std::uint16_t)(port > 0 && port < 65536 ? port : 7777));
    }
    engine.loop([&] { game.frame(); });
  }
  return 0;
}

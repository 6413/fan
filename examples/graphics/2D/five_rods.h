#pragma once
// Physics and the two drivers for five_rods.cpp and five_rods_train.cpp. Nothing here knows about fan or drawing.
// It has no includes: do import std (or include the std headers) first.
//
// calculated_t follows a swing-up that was worked out beforehand and corrects small errors along the way.
// learned_t is two small networks that learned to do the same by copying it.
// Both first calm the rods down until they hang still, then swing them up and hold them there.
#include "double_pendulum_brain.h"               // for its network, dp::net_t

namespace rods {
  constexpr float PI = 3.14159265f;

  // ---- physics: a cart on a rail with a chain of rods, a weight at the end of each ----
  constexpr int R = 5;
  constexpr float CART_MASS = 1.f, MASS = 0.15f, LEN = 0.4f, GRAVITY = 9.81f;
  constexpr float RAIL = 2.4f;                   // the cart may go this far to each side
  constexpr float MAX_FORCE = 25.f;              // newton
  constexpr float STEP = 0.02f;                  // seconds between two decisions
  constexpr int SUBSTEPS = 2;

  // floats to play and train, doubles to search for swing-ups
  template <typename T>
  struct basic_state_t {
    T x = 0, v = 0;                              // cart
    T a[R], w[R];                                // rods: angle from straight up, and how fast it turns

    basic_state_t() { std::fill(a, a + R, T(PI)); std::fill(w, w + R, T(0)); }
  };
  using state_t = basic_state_t<float>;

  // a force on one joint in newton, up is positive y (the mouse). Joint R is the cart itself
  struct hand_t { int joint = -1; float x = 0, y = 0; };

  // solves A * out = b for a symmetric positive A, out in b
  template <typename T, int N>
  void solve(T (&A)[N][N], T (&b)[N]) {
    for (int k = 0; k < N; ++k) {
      for (int i = k + 1; i < N; ++i) {
        const T f = A[i][k] / A[k][k];
        for (int j = k; j < N; ++j) A[i][j] -= f * A[k][j];
        b[i] -= f * b[k];
      }
    }
    for (int i = N; i-- > 0;) {
      for (int j = i + 1; j < N; ++j) b[i] -= A[i][j] * b[j];
      b[i] /= A[i][i];
    }
  }

  // the weight that hangs on a rod: its own and all further out
  constexpr float carried(int rod) { return MASS * (R - rod); }

  template <typename T>
  basic_state_t<T> derivative(const basic_state_t<T>& s, T force, hand_t hand = {}) {
    constexpr T friction = T(0.002);             // in the joints
    T S[R], C[R], A[R + 1][R + 1], b[R + 1];
    for (int i = 0; i < R; ++i) { S[i] = std::sin(s.a[i]); C[i] = std::cos(s.a[i]); }
    A[0][0] = CART_MASS + carried(0);
    b[0] = force - T(0.1) * s.v;
    for (int i = 0; i < R; ++i) {
      A[0][i + 1] = A[i + 1][0] = carried(i) * LEN * C[i];
      b[0] += carried(i) * LEN * s.w[i] * s.w[i] * S[i];
      b[i + 1] = carried(i) * GRAVITY * LEN * S[i];
      for (int j = 0; j < R; ++j) {
        const T m = carried(std::max(i, j)) * LEN * LEN;
        A[i + 1][j + 1] = m * (C[i] * C[j] + S[i] * S[j]);
        b[i + 1] -= m * s.w[j] * s.w[j] * (S[i] * C[j] - C[i] * S[j]);
      }
      b[i + 1] -= friction * (s.w[i] - (i ? s.w[i - 1] : T(0)));
      if (i + 1 < R) b[i + 1] += friction * (s.w[i + 1] - s.w[i]);
    }
    if (hand.joint >= 0) {
      b[0] += hand.x;
      if (hand.joint < R) for (int i = 0; i <= hand.joint; ++i) b[i + 1] += LEN * (hand.x * C[i] - hand.y * S[i]);
    }
    solve(A, b);
    basic_state_t<T> d;
    d.x = s.v;
    d.v = b[0];
    for (int i = 0; i < R; ++i) { d.a[i] = s.w[i]; d.w[i] = b[i + 1]; }
    return d;
  }

  template <typename T>
  basic_state_t<T> add(basic_state_t<T> s, const basic_state_t<T>& d, T h) {
    s.x += d.x * h;
    s.v += d.v * h;
    for (int i = 0; i < R; ++i) { s.a[i] += d.a[i] * h; s.w[i] += d.w[i] * h; }
    return s;
  }

  template <typename T>
  void simulate(basic_state_t<T>& s, T force, hand_t hand = {}) {
    const T h = T(STEP) / SUBSTEPS;
    for (int i = 0; i < SUBSTEPS; ++i) {
      const auto k1 = derivative(s, force, hand), k2 = derivative(add(s, k1, h / 2), force, hand),
        k3 = derivative(add(s, k2, h / 2), force, hand), k4 = derivative(add(s, k3, h), force, hand);
      s = add(add(add(add(s, k1, h / 6), k2, h / 3), k3, h / 3), k4, h / 6);
    }
  }

  // the ends of the rail stop the cart dead, and the rods swing on
  inline void end_stop(state_t& s) {
    if (std::abs(s.x) <= RAIL) return;
    s.x = std::copysign(RAIL, s.x);
    if (s.v * s.x <= 0) return;
    float A[R][R], b[R];
    for (int i = 0; i < R; ++i) {
      b[i] = carried(i) * LEN * std::cos(s.a[i]) * s.v;
      for (int j = 0; j < R; ++j) A[i][j] = carried(std::max(i, j)) * LEN * LEN * std::cos(s.a[i] - s.a[j]);
    }
    solve(A, b);
    for (int i = 0; i < R; ++i) s.w[i] += b[i];
    s.v = 0;
  }

  // one decision: push from -1 to 1
  inline void step(state_t& s, float push, hand_t hand = {}) {
    simulate(s, std::clamp(push, -1.f, 1.f) * MAX_FORCE, hand);
    for (float& w : s.w) w = std::clamp(w, -40.f, 40.f);
    end_stop(s);
  }

  // 1 = all straight up, -1 = all hanging
  inline float height(const state_t& s) {
    float h = 0;
    for (float a : s.a) h += std::cos(a);
    return h / R;
  }

  inline bool balanced(const state_t& s) {
    return std::all_of(s.a, s.a + R, [](float a) { return std::cos(a) > 0.9f; });
  }

  // ---- files: plain numbers one after another ----
  template <typename T>
  bool read_numbers(std::istream& in, T* to, std::size_t count) {
    return bool(in.read(reinterpret_cast<char*>(to), std::streamsize(count * sizeof(T))));
  }
  template <typename T>
  void write_numbers(std::ostream& out, const T* from, std::size_t count) {
    out.write(reinterpret_cast<const char*>(from), std::streamsize(count * sizeof(T)));
  }

  // ---- the calculated driver ----
  constexpr int SIZE = 2 + 2 * R;                // numbers in a state
  using row_t = std::array<float, SIZE>;         // a state, or how hard to push back for each number in it

  inline row_t to_row(const state_t& s) {
    row_t r;
    r[0] = s.x;
    r[1] = s.v;
    for (int i = 0; i < R; ++i) { r[2 + i] = s.a[i]; r[2 + R + i] = s.w[i]; }
    return r;
  }

  // a swing-up from hanging still, step by step
  struct plan_t {
    std::vector<float> force;
    std::vector<row_t> pose, fix;                // where it should be, and how to correct what is off
    row_t top{}, hang{};                         // the corrections to stand at the top, and to calm down

    int length() const { return int(force.size()); }

    bool load(const std::string& path) {
      std::ifstream in(path, std::ios::binary);
      std::int32_t count = 0;
      if (!read_numbers(in, &count, 1) || count < 1 || count > 5000) return false;
      force.resize(count);
      pose.resize(count);
      fix.resize(count);
      return read_numbers(in, force.data(), count) && read_numbers(in, pose.data(), count) && read_numbers(in, fix.data(), count)
        && read_numbers(in, &top, 1) && read_numbers(in, &hang, 1);
    }
    void save(const std::string& path) const {
      std::ofstream out(path, std::ios::binary);
      const std::int32_t count = length();
      write_numbers(out, &count, 1);
      write_numbers(out, force.data(), count);
      write_numbers(out, pose.data(), count);
      write_numbers(out, fix.data(), count);
      write_numbers(out, &top, 1);
      write_numbers(out, &hang, 1);
    }

    // the push at a step of the swing-up. After its end: hold at the top
    float push(const state_t& s, int step) const {
      const row_t now = to_row(s);
      float f = 0;
      if (step < length()) {
        f = force[step];
        for (int i = 0; i < SIZE; ++i) f -= fix[step][i] * (now[i] - pose[step][i]);
      }
      else for (int i = 0; i < SIZE; ++i) f -= top[i] * now[i];
      return f / MAX_FORCE;
    }
    // the push that makes the rods hang still in the middle
    float calm(const state_t& s) const {
      row_t now = to_row(s);
      float f = 0;
      for (int i = 0; i < R; ++i) now[2 + i] = std::remainder(now[2 + i] - PI, 2 * PI);
      for (int i = 0; i < SIZE; ++i) f -= hang[i] * now[i];
      return f / MAX_FORCE;
    }
    // how far the rods are from the plan, all angles together
    float off(const state_t& s, int step) const {
      float sum = 0;
      for (int i = 0; i < R; ++i) sum += std::abs(s.a[i] - pose[step][2 + i]);
      return sum;
    }
  };

  // hanging still enough to begin
  inline bool still(const state_t& s) {
    if (std::abs(s.x) > 0.08f || std::abs(s.v) > 0.03f) return false;
    for (int i = 0; i < R; ++i) if (std::cos(s.a[i]) > -0.9998f || std::abs(s.w[i]) > 0.03f) return false;
    return true;
  }

  // when to calm down and when to swing up, the same for both drivers
  struct stage_t {
    bool swinging = false;
    int step = 0;                                // since the swing-up began

    void next(state_t& s, int length, bool lost) {
      if (swinging && (lost || (step > length + 50 && height(s) < 0.5f))) swinging = false;
      if (!swinging && still(s)) {
        swinging = true;
        step = 0;
        for (float& a : s.a) a -= 2 * PI * std::floor(a / (2 * PI)); // forget whole turns
      }
    }
  };

  struct calculated_t {
    plan_t plan;
    stage_t stage;

    float decide(state_t& s) {
      stage.next(s, plan.length(), stage.step < plan.length() && plan.off(s, stage.step) > 2.f);
      return stage.swinging ? plan.push(s, stage.step++) : plan.calm(s);
    }
  };

  // ---- the learned driver ----
  constexpr int OBS = 3 + 5 * R;                 // what a network sees of the cart and the rods
  constexpr int CLOCK = 17;                      // how far into the swing-up it is, as soft marks along the way
  constexpr int SWING_INPUTS = OBS + CLOCK + OBS * CLOCK;

  inline std::array<float, OBS> observe(const state_t& s) {
    std::array<float, OBS> o;
    o[0] = s.x / RAIL;
    o[1] = s.v / 3.f;
    for (int i = 0; i < R; ++i) {
      o[2 + i * 3] = std::sin(s.a[i]);
      o[3 + i * 3] = std::cos(s.a[i]);
      o[4 + i * 3] = s.w[i] / 8.f;
      // five rods fall over from tiny tilts: how each leans against the one under it, and how that changes, enlarged
      o[2 + 3 * R + i] = std::clamp(30.f * std::sin(s.a[i] - (i ? s.a[i - 1] : 0.f)), -2.f, 2.f);
      o[2 + 4 * R + i] = std::clamp(4.f * (s.w[i] - (i ? s.w[i - 1] : 0.f)), -2.f, 2.f);
    }
    o[2 + 5 * R] = std::clamp(3.f * s.v, -2.f, 2.f);
    return o;
  }

  // for the swing-up: the rods, the clock, and the rods once per mark, so it can react differently at each moment.
  // gap: numbers of one sample are this far apart, as dp::net_t wants them
  inline void observe_swing(const state_t& s, int step, int length, float* out, std::size_t gap = 1) {
    const auto seen = observe(s);
    float mark[CLOCK];
    for (int k = 0; k + 1 < CLOCK; ++k) {
      const float d = float(step) / length * (CLOCK - 2) - k;
      mark[k] = step < length ? std::exp(-d * d) : 0.f;
    }
    mark[CLOCK - 1] = step >= length;            // it should be standing
    auto put = [&](float v) { *out = v; out += gap; };
    for (float v : seen) put(v);
    for (float m : mark) put(m);
    for (float m : mark) for (float v : seen) put(m * v);
  }

  struct learned_t {
    dp::net_t calm, swing;
    int length = 0;                              // steps in the swing-up it learned
    stage_t stage;

    static float ask(dp::net_t& net) {
      net.forward(1);
      return std::clamp(net.value.back()[0], -1.f, 1.f);
    }
    float calm_push(const state_t& s) {
      const auto seen = observe(s);
      calm.value[0].assign(seen.begin(), seen.end());
      return ask(calm);
    }
    float swing_push(const state_t& s, int step) {
      swing.value[0].resize(SWING_INPUTS);
      observe_swing(s, step, length, swing.value[0].data());
      return ask(swing);
    }
    float decide(state_t& s) {
      stage.next(s, length, false);
      return stage.swinging ? swing_push(s, stage.step++) : calm_push(s);
    }
  };

  // length: only the swing-up network has one
  inline bool load_network(const std::string& path, dp::net_t& net, int inputs, int* length = nullptr) {
    std::ifstream in(path, std::ios::binary);
    std::int32_t head[2] = {};                   // neurons in each hidden layer, steps
    if (!read_numbers(in, head, 2) || head[0] < 1 || head[0] > 1024 || (length && head[1] < 1)) return false;
    dp::net_t fresh;
    std::mt19937 rng;
    fresh.init({ inputs, head[0], head[0], 1 }, 1.f, rng);
    for (std::size_t l = 0; l < fresh.weight.size(); ++l) {
      if (!read_numbers(in, fresh.weight[l].data(), fresh.weight[l].size())) return false;
      if (!read_numbers(in, fresh.bias[l].data(), fresh.bias[l].size())) return false;
    }
    net = std::move(fresh);
    if (length) *length = head[1];
    return true;
  }
  // written beside it first: one that is stopped half way leaves the old file whole
  inline bool save_network(const std::string& path, const dp::net_t& net, int length = 0) {
    {
      std::ofstream out(path + ".new", std::ios::binary);
      const std::int32_t head[2] = { net.sizes[1], length };
      write_numbers(out, head, 2);
      for (std::size_t l = 0; l < net.weight.size(); ++l) {
        write_numbers(out, net.weight[l].data(), net.weight[l].size());
        write_numbers(out, net.bias[l].data(), net.bias[l].size());
      }
      if (!out) return false;
    }
    std::error_code failed;
    std::filesystem::rename(path + ".new", path, failed);
    return !failed;
  }
}

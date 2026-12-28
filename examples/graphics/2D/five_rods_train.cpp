// Makes the files five_rods.cpp loads. A console program that needs nothing of fan, only a C++23 compiler:
//   clang++ -std=c++23 -O3 -march=native -ffast-math five_rods_train.cpp -o train
//   ./train plan 60 1                           looks 60 s for swing-ups, seed 1: writes plan_<try>.bin
//   ./train calm plan_7.bin 60                  the network that calms the rods down: calm.bin
//   ./train swing plan_7.bin swing_1.bin 900    the network that copies this swing-up, 15 minutes
// Each uses one thread, start several with other seeds or names. "swing" goes on from its file if there is one.
//
// Learning by trying alone never found the swing-up. Now it is calculated (iLQR: improve a guess step by step, using
// how each push changes everything after it), then a network drives and is told at each step what the calculation
// would have done (DAgger). So it also learns what to do after its own mistakes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "five_rods.h"

using namespace rods;

namespace {
  std::mt19937 rng;
  float uniform(float from = -1, float to = 1) { return std::uniform_real_distribution<float>(from, to)(rng); }

  struct timer_t {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); }
  };

  state_t hanging(float tilt, float far) {
    state_t s;
    s.x = far * uniform();
    for (float& a : s.a) a = PI + tilt * uniform();
    return s;
  }

  // ---- calculating a swing-up ----
  using vec_t = std::array<double, SIZE>;
  using mat_t = std::array<vec_t, SIZE>;
  using exact_t = basic_state_t<double>;

  // cart place and speed, then all angles, then all their speeds
  double& number(exact_t& s, int i) { return i == 0 ? s.x : i == 1 ? s.v : i < 2 + R ? s.a[i - 2] : s.w[i - 2 - R]; }
  vec_t to_vec(exact_t s) { vec_t v; for (int i = 0; i < SIZE; ++i) v[i] = number(s, i); return v; }

  mat_t multiply(const mat_t& a, const mat_t& b) {
    mat_t o{};
    for (int i = 0; i < SIZE; ++i) for (int k = 0; k < SIZE; ++k) for (int j = 0; j < SIZE; ++j) o[i][j] += a[i][k] * b[k][j];
    return o;
  }
  mat_t transpose(const mat_t& a) {
    mat_t o;
    for (int i = 0; i < SIZE; ++i) for (int j = 0; j < SIZE; ++j) o[i][j] = a[j][i];
    return o;
  }
  // rounding errors grow without this
  void make_symmetric(mat_t& a) { for (int i = 0; i < SIZE; ++i) for (int j = 0; j < i; ++j) a[i][j] = a[j][i] = 0.5 * (a[i][j] + a[j][i]); }

  // how the next state changes with this state (A) and with the force (B)
  void linearize(const exact_t& s, double force, mat_t& A, vec_t& B) {
    constexpr double e = 1e-5;
    auto after = [](exact_t s, double f) { simulate(s, f); return to_vec(s); };
    for (int j = 0; j < SIZE; ++j) {
      exact_t more = s, less = s;
      number(more, j) += e;
      number(less, j) -= e;
      const vec_t p = after(more, force), m = after(less, force);
      for (int i = 0; i < SIZE; ++i) A[i][j] = (p[i] - m[i]) / (2 * e);
    }
    const vec_t p = after(s, force + e), m = after(s, force - e);
    for (int i = 0; i < SIZE; ++i) B[i] = (p[i] - m[i]) / (2 * e);
  }

  // one step of the best feedback (LQR), from the end backwards: P is what an error costs from here on
  row_t best_feedback(mat_t& P, const mat_t& A, const vec_t& B) {
    vec_t PB{}, K{};
    for (int i = 0; i < SIZE; ++i) for (int j = 0; j < SIZE; ++j) PB[i] += P[i][j] * B[j];
    double q = 0.01;
    for (int i = 0; i < SIZE; ++i) q += B[i] * PB[i];
    for (int j = 0; j < SIZE; ++j) { for (int i = 0; i < SIZE; ++i) K[j] += PB[i] * A[i][j]; K[j] /= q; }
    P = multiply(transpose(A), multiply(P, A));
    for (int i = 0; i < SIZE; ++i) for (int j = 0; j < SIZE; ++j) P[i][j] -= K[i] * K[j] * q;
    for (int i = 0; i < SIZE; ++i) P[i][i] += i == 0 ? 1. : i == 1 ? 0.1 : i < 2 + R ? 5. : 0.1;
    make_symmetric(P);
    row_t k;
    for (int i = 0; i < SIZE; ++i) k[i] = float(K[i]);
    return k;
  }
  row_t feedback_at(const exact_t& s, mat_t& P) {
    mat_t A;
    vec_t B;
    linearize(s, 0, A, B);
    P = {};
    for (int i = 0; i < SIZE; ++i) P[i][i] = 1;
    row_t k{};
    for (int i = 0; i < 4000; ++i) k = best_feedback(P, A, B);
    return k;
  }

  struct search_t {
    std::vector<exact_t> pose;                   // one more than the pushes
    std::vector<double> push;                    // any number, squeezed into what the motor can do
    double cost = 0;
    double end_weight = 3;                       // how much standing at the end counts, grows during the search

    static double force(double u) { return 0.95 * MAX_FORCE * std::tanh(u); }
    static double past_edge(double x) { return std::max(std::abs(x) - 2., 0.); }

    static double weight_at_end(int i) { return i == 0 ? 0.1 : i == 1 ? 0.3 : i < 2 + R ? 1. : 0.05; }

    double total() const {
      double sum = 0;
      for (std::size_t t = 0; t < push.size(); ++t) {
        const double edge = past_edge(pose[t].x);
        sum += 0.0005 * push[t] * push[t] + 200 * edge * edge;
        for (double w : pose[t].w) sum += 2e-5 * w * w;
      }
      const vec_t end = to_vec(pose.back());
      for (int i = 0; i < SIZE; ++i) sum += end_weight * weight_at_end(i) * end[i] * end[i];
      return sum;
    }
    // the worst rod at the end, 0 is standing still
    double miss() const {
      double worst = 0;
      for (int i = 0; i < R; ++i) worst = std::max(worst, std::abs(pose.back().a[i]) + 0.1 * std::abs(pose.back().w[i]));
      return worst;
    }

    void first_guess(int steps) {
      exact_t s;
      pose = { s };
      push.clear();
      const double speed = uniform(0.3f, 0.8f), phase = uniform(0, 2 * PI), size = uniform(0.1f, 0.7f);
      std::normal_distribution<double> normal;
      double drift = 0;
      for (int t = 0; t < steps; ++t) {
        drift = 0.95 * drift + 0.1 * normal(rng);
        push.push_back(size * std::sin(2 * PI * speed * t * STEP + phase) + drift - 0.3 * s.x - 0.2 * s.v);
        simulate(s, force(push.back()));
        pose.push_back(s);
      }
      cost = total();
    }

    // true: it ends standing
    bool improve(const timer_t& timer, double seconds) {
      const int steps = int(push.size());
      std::vector<mat_t> A(steps);
      std::vector<vec_t> B(steps), K(steps);
      std::vector<double> k(steps);
      double careful = 1e-3, before = 1e18;
      int stuck = 0;
      for (int round = 0; round < 1500 && timer.seconds() < seconds; ++round) {
        for (int t = 0; t < steps; ++t) {
          linearize(pose[t], force(push[t]), A[t], B[t]);
          const double squeeze = std::tanh(push[t]), slope = 0.95 * MAX_FORCE * (1 - squeeze * squeeze) + 1e-3;
          for (double& b : B[t]) b *= slope;
        }
        while (!better(A, B, K, k, careful)) if ((careful *= 8) > 1e6) break;
        if (careful <= 1e6) careful = std::max(careful / 3, 1e-9);
        const double off = miss();
        if (off < 1e-3) return true;
        stuck = before - cost < cost * 1e-3 || careful > 1e6 ? stuck + 1 : 0;
        before = cost;
        if (stuck >= 4) {
          if ((off > 0.6 && end_weight > 50) || end_weight > 1e7) break;
          end_weight *= 4;
          cost = total();
          before = 1e18;
          careful = std::clamp(careful, 1e-6, 1.);
          stuck = 0;
        }
        if (round > 120 && off > 2) break;
      }
      return miss() < 0.02;
    }

  private:
    bool better(const std::vector<mat_t>& A, const std::vector<vec_t>& B, std::vector<vec_t>& K, std::vector<double>& k, double careful) {
      const int steps = int(push.size());
      mat_t P{};                                 // what is left to pay, as a bowl around the present way: slope q, bend P
      vec_t q{};
      const vec_t end = to_vec(pose.back());
      for (int i = 0; i < SIZE; ++i) { P[i][i] = 2 * end_weight * weight_at_end(i); q[i] = P[i][i] * end[i]; }
      for (int t = steps; t-- > 0;) {
        vec_t PB{}, Qux{}, Qx{};
        for (int i = 0; i < SIZE; ++i) for (int j = 0; j < SIZE; ++j) PB[i] += P[i][j] * B[t][j];
        double Quu = 0.001, Qu = 0.001 * push[t], size = 0;
        for (int i = 0; i < SIZE; ++i) { Quu += B[t][i] * PB[i]; Qu += B[t][i] * q[i]; size += B[t][i] * B[t][i]; }
        for (int i = 0; i < SIZE; ++i) for (int j = 0; j < SIZE; ++j) { Qux[j] += PB[i] * A[t][i][j]; Qx[j] += q[i] * A[t][i][j]; }
        mat_t Qxx = multiply(transpose(A[t]), multiply(P, A[t]));
        if (const double edge = past_edge(pose[t].x); edge > 0) { Qx[0] += std::copysign(400 * edge, pose[t].x); Qxx[0][0] += 400; }
        for (int i = 0; i < R; ++i) { Qx[2 + R + i] += 4e-5 * pose[t].w[i]; Qxx[2 + R + i][2 + R + i] += 4e-5; }
        const double held_back = Quu + careful * (1 + size * end_weight);
        k[t] = -Qu / held_back;
        for (int j = 0; j < SIZE; ++j) K[t][j] = -Qux[j] / held_back;
        for (int i = 0; i < SIZE; ++i) {
          q[i] = Qx[i] + K[t][i] * (Quu * k[t] + Qu) + Qux[i] * k[t];
          for (int j = 0; j < SIZE; ++j) P[i][j] = Qxx[i][j] + K[t][i] * (Quu * K[t][j] + Qux[j]) + Qux[i] * K[t][j];
        }
        make_symmetric(P);
      }
      for (double part = 1; part > 1e-4; part *= 0.5) {
        search_t next;
        next.end_weight = end_weight;
        next.pose = { pose[0] };
        for (int t = 0; t < steps; ++t) {
          const vec_t is = to_vec(next.pose[t]), was = to_vec(pose[t]);
          double u = push[t] + part * k[t];
          for (int i = 0; i < SIZE; ++i) u += K[t][i] * (is[i] - was[i]);
          if (!(std::abs(u) < 50)) break;        // also when it is not a number
          next.push.push_back(std::clamp(u, -3., 3.));
          exact_t s = next.pose[t];
          simulate(s, force(next.push.back()));
          next.pose.push_back(s);
        }
        if (int(next.push.size()) < steps) continue;
        next.cost = next.total();
        if (next.cost < cost) { *this = std::move(next); return true; }
      }
      return false;
    }
  };

  plan_t with_feedback(const search_t& found) {
    plan_t plan;
    mat_t P, unused;
    plan.hang = feedback_at(exact_t(), unused);
    exact_t up;
    std::fill(up.a, up.a + R, 0.);
    plan.top = feedback_at(up, P);
    const int steps = int(found.push.size());
    plan.force.resize(steps);
    plan.pose.resize(steps);
    plan.fix.resize(steps);
    for (int t = steps; t-- > 0;) {
      mat_t A;
      vec_t B;
      plan.force[t] = float(search_t::force(found.push[t]));
      linearize(found.pose[t], search_t::force(found.push[t]), A, B);
      plan.fix[t] = best_feedback(P, A, B);
      const vec_t v = to_vec(found.pose[t]);
      std::copy(v.begin(), v.end(), plan.pose[t].begin());
    }
    return plan;
  }

  // how many of 32 carts stand for 20 s, from hanging any way
  template <typename driver_t>
  int standing(const driver_t& fresh, float tilt, float far, bool calm_first) {
    int good = 0;
    for (int n = 0; n < 32; ++n) {
      driver_t driver = fresh;
      state_t s = hanging(tilt, far);
      driver.stage.swinging = !calm_first;
      int held = 0;
      for (int t = 0; t < 3000 && held < 1000; ++t) {
        step(s, driver.decide(s));
        if (!driver.stage.swinging && !calm_first) break;
        held = balanced(s) ? held + 1 : 0;
      }
      good += held >= 1000;
    }
    return good;
  }

  int find_plans(double seconds, int seed) {
    timer_t timer;
    int found = 0;
    for (int n = seed * 100000; timer.seconds() < seconds; ++n) {
      rng.seed(n);
      search_t search;
      search.first_guess(125 + 25 * (n % 5));    // 2.5 to 4.5 seconds
      if (!search.improve(timer, seconds)) continue;
      const calculated_t driver{ with_feedback(search) };
      const int good = standing(driver, 0.1f, 0.8f, true);
      std::printf("%4.0f s  try %d: %.1f s long, stands %d/32\n", timer.seconds(), n, search.push.size() * STEP, good);
      std::fflush(stdout);
      if (good < 32) continue;
      driver.plan.save("plan_" + std::to_string(n) + ".bin");
      ++found;
    }
    std::printf("%d swing-ups saved\n", found);
    return found == 0;
  }

  // ---- learning to copy ----
  constexpr int CARTS = 64, BATCH = 256;

  struct lesson_t { state_t s; int step; float push; }; // in this state, at this step, the teacher pushes so

  struct lessons_t {
    std::vector<lesson_t> all;
    std::size_t oldest = 0;

    void add(const lesson_t& l) {
      if (all.size() < 500000) all.push_back(l);
      else all[oldest++ % all.size()] = l;
    }
    // see(lesson, where to, gap) fills in what the network sees
    void teach(dp::net_t& net, int turns, float speed, auto&& see) {
      for (int turn = 0; turn < turns; ++turn) {
        std::array<float, BATCH> want;
        net.value[0].resize(std::size_t(net.sizes[0]) * BATCH);
        for (int b = 0; b < BATCH; ++b) {
          const lesson_t& l = all[rng() % all.size()];
          see(l, &net.value[0][b], BATCH);
          want[b] = l.push;
        }
        net.forward(BATCH);
        net.delta.back().resize(BATCH);
        // small errors count almost as much as big ones: standing needs exact pushes
        for (int b = 0; b < BATCH; ++b) net.delta.back()[b] = std::clamp((net.value.back()[b] - want[b]) * 20.f, -1.f, 1.f) / BATCH;
        net.clear_gradients();
        net.backward(BATCH);
        net.adam(speed, 1.f);
      }
    }
  };

  float slower(double part_done) { return 0.03f + 0.97f * std::max(0.f, 1.f - float(part_done)); }

  void observe_apart(const state_t& s, float* out, std::size_t gap) {
    for (float v : observe(s)) { *out = v; out += gap; }
  }

  int learn_calm(const std::string& plan_file, double seconds) {
    learned_t driver;
    plan_t teacher;
    if (!teacher.load(plan_file)) { std::puts("cannot read the plan"); return 1; }
    dp::net_t& net = driver.calm;
    net.init({ OBS, 64, 64, 1 }, 0.1f, rng);
    auto fallen = [] {
      const float wild = std::pow(uniform(0, 1), 2.f);
      state_t s = hanging(PI * wild, 2.3f * std::sqrt(wild));
      s.v = 2 * wild * uniform();
      for (float& w : s.w) w = 8 * wild * uniform();
      return s;
    };
    std::vector<state_t> carts(CARTS);
    std::vector<int> age(CARTS);
    for (int i = 0; i < CARTS; ++i) { carts[i] = fallen(); age[i] = int(uniform(0, 500)); }
    lessons_t lessons;
    timer_t timer;
    for (int round = 0; timer.seconds() < seconds; ++round) {
      for (int t = 0; t < 200; ++t) {
        net.value[0].resize(OBS * CARTS);
        for (int i = 0; i < CARTS; ++i) observe_apart(carts[i], &net.value[0][i], CARTS);
        net.forward(CARTS);
        for (int i = 0; i < CARTS; ++i) {
          const float right = std::clamp(teacher.calm(carts[i]), -1.f, 1.f);
          lessons.add({ carts[i], 0, right });
          step(carts[i], (round < 5 && i % 2 ? right : net.value.back()[i]) + 0.01f * uniform());
          if (++age[i] > 500) { carts[i] = fallen(); age[i] = 0; }
        }
      }
      lessons.teach(net, 200, 0.002f * slower(timer.seconds() / seconds),
        [](const lesson_t& l, float* out, std::size_t gap) { observe_apart(l.s, out, gap); });
    }
    int calmed = 0;
    for (int n = 0; n < 64; ++n) {
      state_t s = hanging(PI, 2.f);
      for (int t = 0; t < 1500 && !still(s); ++t) step(s, driver.calm_push(s));
      calmed += still(s);
    }
    std::printf("hangs still within 30 s: %d/64\n", calmed);
    return !save_network("calm.bin", net);
  }

  int learn_swing(const std::string& plan_file, const std::string& file, double seconds) {
    plan_t teacher;
    if (!teacher.load(plan_file)) { std::puts("cannot read the plan"); return 1; }
    const int length = teacher.length();
    learned_t driver;
    dp::net_t& net = driver.swing;
    const bool goes_on = load_network(file, net, SWING_INPUTS, &driver.length) && driver.length == length;
    if (!goes_on) net.init({ SWING_INPUTS, 32, 32, 1 }, 0.1f, rng);
    driver.length = length;
    driver.calm.init({ OBS, 1, 1, 1 }, 0.f, rng); // not used here

    auto test = [&] { rng.seed(77); return standing(driver, 0.01f, 0.05f, false); };
    int best = goes_on ? test() : -1;
    if (goes_on) std::printf("goes on from %s: %d/32\n", file.c_str(), best);

    struct cart_t { state_t s; int step; float help; }; // help: how often the teacher drives
    std::vector<cart_t> carts(CARTS);
    float help = goes_on ? 0.f : 1.f;
    auto begin = [&] {
      cart_t c{ {}, 0, help * uniform(0, 2) };
      const float kind = uniform(0, 1);
      if (kind < 0.5f) {
        c.s = hanging(0.03f, 0.1f);
        for (float& w : c.s.w) w = 0.02f * uniform();
        return c;
      }
      // anywhere along the way, more often in the last second, or at the top
      c.step = kind < 0.7f ? int(uniform(0, 0.999f) * length) : kind < 0.88f ? length - 1 - int(uniform(0, 49)) : length;
      const row_t near = c.step < length ? teacher.pose[c.step] : row_t{};
      c.s.x = near[0] + 0.05f * uniform();
      c.s.v = near[1] + 0.02f * uniform();
      for (int i = 0; i < R; ++i) { c.s.a[i] = near[2 + i] + 0.0005f * uniform(); c.s.w[i] = near[2 + R + i] + 0.002f * uniform(); }
      if (kind > 0.95f) c.help = 1;
      return c;
    };

    lessons_t lessons;
    timer_t timer;
    double told = 0;
    for (int round = 0; timer.seconds() < seconds; ++round) {
      if (!goes_on) help = std::max(0.f, 1 - round / 15.f);
      for (auto& c : carts) c = begin();
      for (int t = 0; t < 400; ++t) {
        net.value[0].resize(std::size_t(SWING_INPUTS) * CARTS);
        for (int i = 0; i < CARTS; ++i) observe_swing(carts[i].s, carts[i].step, length, &net.value[0][i], CARTS);
        net.forward(CARTS);
        for (int i = 0; i < CARTS; ++i) {
          cart_t& c = carts[i];
          const float right = std::clamp(teacher.push(c.s, c.step), -1.f, 1.f);
          lessons.add({ c.s, c.step, right });
          step(c.s, (uniform(0, 1) < c.help ? right : net.value.back()[i]) + 0.01f * uniform());
          ++c.step;
          const bool lost = c.step < length ? teacher.off(c.s, c.step) > 0.6f : height(c.s) < 0.9f;
          if (lost || std::abs(c.s.x) >= RAIL || c.step > length + 150) c = begin();
        }
      }
      const float speed = goes_on ? 0.0005f * std::min(round / 20.f, 1.f) : 0.002f;
      lessons.teach(net, 300, speed * slower(timer.seconds() / seconds),
        [&](const lesson_t& l, float* out, std::size_t gap) { observe_swing(l.s, l.step, length, out, gap); });
      if (timer.seconds() - told < 10 && timer.seconds() < seconds) continue;
      told = timer.seconds();
      const int good = test();
      rng.seed(std::uint32_t(round * 7919 + 1)); // the test always takes the same starts, the practice should not
      std::printf("%4.0f s  swings up and stands %d/32\n", told, good);
      std::fflush(stdout);
      if (good >= best && save_network(file, net, length)) best = good;
    }
    std::printf("best: %d/32, in %s\n", best, file.c_str());
    return 0;
  }
}

int main(int count, char** args) {
  const std::string what = count > 1 ? args[1] : "";
  rng.seed(1);
  if (what == "plan" && count == 4) return find_plans(std::atof(args[2]), std::atoi(args[3]));
  if (what == "calm" && count == 4) return learn_calm(args[2], std::atof(args[3]));
  if (what == "swing" && count == 5) return learn_swing(args[2], args[3], std::atof(args[4]));
  std::puts("plan <seconds> <seed> | calm <plan> <seconds> | swing <plan> <network> <seconds>");
  return 1;
}

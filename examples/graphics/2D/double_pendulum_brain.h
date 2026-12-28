#pragma once
// Physics and learning for double_pendulum.cpp. Nothing here knows about fan or drawing.
//
// The learner is PPO (proximal policy optimization) written out by hand: one small network picks the push on
// the cart, a second one guesses how much reward is still to come. Many carts practice at once, then both
// networks are nudged towards whatever went better than guessed. It is never told how a pendulum works.
// It has no includes: do import std (or include the std headers) first. Staying free of fan lets the learning be
// tuned in a plain console program.
// All work is cut into small slices (trainer_t::work) so it fits between two frames on the main thread.
namespace dp {
  constexpr float PI = 3.14159265f;

  // ---- physics: a cart on a rail with two rods, a weight at the end of each ----
  constexpr float CART_MASS = 1.f, MASS1 = 0.25f, MASS2 = 0.25f, LEN1 = 0.6f, LEN2 = 0.6f, GRAVITY = 9.81f;
  constexpr float RAIL = 2.4f;         // the cart may go this far to each side
  constexpr float MAX_FORCE = 25.f;    // newton
  constexpr float STEP = 0.02f;        // seconds between two decisions
  constexpr int SUBSTEPS = 2;
  constexpr int OBS = 8;

  struct state_t {
    float x = 0, a1 = PI, a2 = PI;     // cart position, rod angles from straight up
    float v = 0, w1 = 0, w2 = 0;
  };

  // a force on the tip, up is positive y (the mouse)
  struct pull_t { float x = 0, y = 0; };

  inline state_t derivative(const state_t& s, float force, pull_t pull = {}) {
    const float m12 = MASS1 + MASS2;
    float s1 = std::sin(s.a1), c1 = std::cos(s.a1), s2 = std::sin(s.a2), c2 = std::cos(s.a2);
    float s12 = s1 * c2 - c1 * s2, c12 = c1 * c2 + s1 * s2;
    // mass matrix (symmetric) * accelerations = r
    float a = CART_MASS + m12, b = m12 * LEN1 * c1, c = MASS2 * LEN2 * c2;
    float d = m12 * LEN1 * LEN1, e = MASS2 * LEN1 * LEN2 * c12, f = MASS2 * LEN2 * LEN2;
    float joint = 0.002f * (s.w2 - s.w1);
    float r0 = force - 0.1f * s.v + m12 * LEN1 * s.w1 * s.w1 * s1 + MASS2 * LEN2 * s.w2 * s.w2 * s2 + pull.x;
    float r1 = m12 * GRAVITY * LEN1 * s1 - MASS2 * LEN1 * LEN2 * s.w2 * s.w2 * s12 - 0.002f * s.w1 + joint + LEN1 * (c1 * pull.x - s1 * pull.y);
    float r2 = MASS2 * GRAVITY * LEN2 * s2 + MASS2 * LEN1 * LEN2 * s.w1 * s.w1 * s12 - joint + LEN2 * (c2 * pull.x - s2 * pull.y);
    float i00 = d * f - e * e, i01 = c * e - b * f, i02 = b * e - c * d;
    float i11 = a * f - c * c, i12 = b * c - a * e, i22 = a * d - b * b;
    float inv = 1.f / (a * i00 + b * i01 + c * i02);
    return { s.v, s.w1, s.w2,
      (i00 * r0 + i01 * r1 + i02 * r2) * inv,
      (i01 * r0 + i11 * r1 + i12 * r2) * inv,
      (i02 * r0 + i12 * r1 + i22 * r2) * inv };
  }

  inline state_t add(const state_t& s, const state_t& d, float h) {
    return { s.x + d.x * h, s.a1 + d.a1 * h, s.a2 + d.a2 * h, s.v + d.v * h, s.w1 + d.w1 * h, s.w2 + d.w2 * h };
  }

  // one decision long, action in [-1, 1]
  inline void simulate(state_t& s, float action, pull_t pull = {}) {
    const float h = STEP / SUBSTEPS, force = std::clamp(action, -1.f, 1.f) * MAX_FORCE;
    for (int i = 0; i < SUBSTEPS; ++i) {
      state_t k1 = derivative(s, force, pull), k2 = derivative(add(s, k1, h / 2), force, pull);
      state_t k3 = derivative(add(s, k2, h / 2), force, pull), k4 = derivative(add(s, k3, h), force, pull);
      s = add(add(add(add(s, k1, h / 6), k2, h / 3), k3, h / 3), k4, h / 6);
    }
    s.w1 = std::clamp(s.w1, -40.f, 40.f);
    s.w2 = std::clamp(s.w2, -40.f, 40.f);
  }

  // height of the tip: 1 = both rods straight up, -1 = hanging
  inline float height(const state_t& s) { return (LEN1 * std::cos(s.a1) + LEN2 * std::cos(s.a2)) / (LEN1 + LEN2); }
  inline bool off_rail(const state_t& s) { return std::abs(s.x) > RAIL; }
  inline bool balanced(const state_t& s) { return std::cos(s.a1) > 0.9f && std::cos(s.a2) > 0.9f; }

  // what the network sees
  inline std::array<float, OBS> observe(const state_t& s) {
    return { s.x / RAIL, s.v / 3.f, std::sin(s.a1), std::cos(s.a1), std::sin(s.a2), std::cos(s.a2), s.w1 / 8.f, s.w2 / 8.f };
  }

  // reward for one decision, 0..1: tip high, near the middle, calm
  inline float reward(const state_t& s, float action) {
    float up = 0.5f + 0.5f * height(s);
    float middle = 1.f - 0.5f * (s.x / RAIL) * (s.x / RAIL);
    float calm = 0.5f + 0.5f / (1.f + 0.05f * (s.w1 * s.w1 + s.w2 * s.w2));
    float gentle = 1.f - 0.1f * std::min(action * action, 1.f);
    return up * up * middle * calm * gentle;
  }

  // ---- a small network: fully connected, tanh inside, plain output ----
  // values are stored [neuron][sample], so every inner loop runs over samples and vectorizes
  struct net_t {
    std::vector<int> sizes;
    std::vector<std::vector<float>> weight, bias, gw, gb, mw, mb, vw, vb;   // per layer; m, v = Adam averages
    std::vector<std::vector<float>> value, delta;                           // per layer of neurons
    int adam_steps = 0;

    void init(std::vector<int> s, float out_scale, std::mt19937& rng) {
      sizes = std::move(s);
      size_t n = sizes.size() - 1;
      for (auto* p : { &weight, &bias, &gw, &gb, &mw, &mb, &vw, &vb }) p->assign(n, {});
      value.assign(n + 1, {});
      delta.assign(n + 1, {});
      adam_steps = 0;
      std::normal_distribution<float> normal;
      for (size_t l = 0; l < n; ++l) {
        size_t nw = size_t(sizes[l]) * sizes[l + 1], nb = sizes[l + 1];
        for (auto* p : { &weight, &gw, &mw, &vw }) (*p)[l].assign(nw, 0.f);
        for (auto* p : { &bias, &gb, &mb, &vb }) (*p)[l].assign(nb, 0.f);
        float scale = (l + 1 == n ? out_scale : 1.4f) / std::sqrt(float(sizes[l]));
        for (float& w : weight[l]) w = normal(rng) * scale;
      }
    }

    // fill value[0] (sizes[0] * batch) first
    void forward(int batch) {
      for (size_t l = 0; l < weight.size(); ++l) {
        int in = sizes[l], out = sizes[l + 1];
        value[l + 1].resize(size_t(out) * batch);
        for (int o = 0; o < out; ++o) {
          float* y = &value[l + 1][size_t(o) * batch];
          std::fill(y, y + batch, bias[l][o]);
          for (int i = 0; i < in; ++i) {
            const float w = weight[l][size_t(o) * in + i];
            const float* x = &value[l][size_t(i) * batch];
            for (int b = 0; b < batch; ++b) y[b] += w * x[b];
          }
          if (l + 1 < weight.size()) {
            for (int b = 0; b < batch; ++b) {   // close to tanh, but cheap
              float v = std::min(std::max(y[b], -3.f), 3.f), q = v * v;
              y[b] = v * (27.f + q) / (27.f + 9.f * q);
            }
          }
        }
      }
    }

    // fill delta.back() with d loss / d output first; adds to the gradients
    void backward(int batch) {
      for (size_t l = weight.size(); l-- > 0;) {
        int in = sizes[l], out = sizes[l + 1];
        if (l) delta[l].assign(size_t(in) * batch, 0.f);
        for (int o = 0; o < out; ++o) {
          const float* d = &delta[l + 1][size_t(o) * batch];
          float sum = 0;
          for (int b = 0; b < batch; ++b) sum += d[b];
          gb[l][o] += sum;
          for (int i = 0; i < in; ++i) {
            const float* x = &value[l][size_t(i) * batch];
            float part[8] = {};                  // eight sums side by side, so this vectorizes too
            int b = 0;
            for (; b + 8 <= batch; b += 8) for (int k = 0; k < 8; ++k) part[k] += d[b + k] * x[b + k];
            float g = 0;
            for (; b < batch; ++b) g += d[b] * x[b];
            for (float p : part) g += p;
            gw[l][size_t(o) * in + i] += g;
            if (l) {
              const float w = weight[l][size_t(o) * in + i];
              float* e = &delta[l][size_t(i) * batch];
              for (int k = 0; k < batch; ++k) e[k] += w * d[k];
            }
          }
        }
        if (l) for (size_t k = 0; k < delta[l].size(); ++k) delta[l][k] *= 1.f - value[l][k] * value[l][k];
      }
    }

    void clear_gradients() {
      for (auto& g : gw) std::fill(g.begin(), g.end(), 0.f);
      for (auto& g : gb) std::fill(g.begin(), g.end(), 0.f);
    }

    void adam(float lr, float max_norm) {
      ++adam_steps;
      double sum = 0;
      for (auto* gs : { &gw, &gb }) for (auto& g : *gs) for (float x : g) sum += double(x) * x;
      float clip = std::min(1.f, max_norm / float(std::sqrt(sum) + 1e-6));
      float c1 = 1.f - std::pow(0.9f, float(adam_steps)), c2 = 1.f - std::pow(0.999f, float(adam_steps));
      auto apply = [&](std::vector<float>& p, std::vector<float>& g, std::vector<float>& m, std::vector<float>& v) {
        for (size_t i = 0; i < p.size(); ++i) {
          float x = g[i] * clip;
          m[i] = 0.9f * m[i] + 0.1f * x;
          v[i] = 0.999f * v[i] + 0.001f * x * x;
          p[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + 1e-5f);
        }
      };
      for (size_t l = 0; l < weight.size(); ++l) {
        apply(weight[l], gw[l], mw[l], vw[l]);
        apply(bias[l], gb[l], mb[l], vb[l]);
      }
    }
  };

  // ---- the learner ----
  enum class task_e { balance, swing_up };   // start upright and don't fall / start hanging and get up there

  inline bool failed(const state_t& s, task_e task) {
    return off_rail(s) || (task == task_e::balance && height(s) < 0.5f);
  }

  struct trainer_t {
    static constexpr int CARTS = 64, ROUND = 128, SAMPLES = CARTS * ROUND;
    static constexpr int CHUNK = 128, CHUNKS_PER_STEP = 8, EPOCHS = 5;
    static constexpr int LIMIT = 500;            // decisions per attempt while training (10 s)
    static constexpr int HIDDEN = 32;
    float gamma = 0.99f, lambda = 0.95f;

    task_e task = task_e::balance;
    std::mt19937 rng;
    net_t policy, critic;
    float min_log_std = -1.6f;   // never stop trying things out: with less it takes twice as long to get up
    float log_std = 0, log_std_grad = 0, log_std_m = 0, log_std_v = 0;
    float lr = 1e-3f;

    std::array<state_t, CARTS> cart;
    std::array<int, CARTS> age{};
    std::array<float, CARTS> total{};

    std::vector<float> obs, act, logp, mean, rew, val, adv, ret;   // [round * CARTS + cart]
    std::vector<uint8_t> done;
    std::vector<int> order;
    int t = 0, epoch = 0, chunk = 0;
    bool updating = false;
    double kl = 0;
    int kl_count = 0;

    // for the display
    uint64_t steps = 0, attempts = 0;
    int rounds = 0;
    double round_reward = 0, round_up = 0;
    std::vector<float> reward_history, up_history;   // per round: average reward, share of time balanced

    trainer_t(task_e k, uint32_t seed) { reset(k, seed); }

    void reset(task_e k, uint32_t seed) {
      task = k;
      rng.seed(seed);
      gamma = k == task_e::balance ? 0.99f : 0.995f;
      policy.init({ OBS, HIDDEN, HIDDEN, 1 }, 0.01f, rng);
      critic.init({ OBS, HIDDEN, HIDDEN, 1 }, 1.f, rng);
      log_std = -0.3f;
      log_std_m = log_std_v = log_std_grad = 0;
      lr = 1e-3f;
      obs.assign(size_t(SAMPLES) * OBS, 0);
      for (auto* v : { &act, &logp, &mean, &rew, &adv, &ret }) v->assign(SAMPLES, 0);
      val.assign(SAMPLES + CARTS, 0);
      done.assign(SAMPLES, 0);
      order.resize(SAMPLES);
      std::iota(order.begin(), order.end(), 0);
      t = epoch = chunk = rounds = 0;
      updating = false;
      steps = attempts = 0;
      round_reward = round_up = 0;
      reward_history.clear();
      up_history.clear();
      for (int i = 0; i < CARTS; ++i) {
        cart[i] = start(true);
        age[i] = int(rng() % LIMIT);   // so they don't all end together
      }
    }

    float uniform(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

    // practice: also begins from other poses, so every part of the way gets tried
    state_t start(bool practice) {
      state_t s;
      float r = uniform(0, 1);
      s.x = uniform(-0.8f, 0.8f);
      if (task == task_e::balance || (practice && r < 0.35f)) {
        s.a1 = uniform(-0.12f, 0.12f);
        s.a2 = uniform(-0.12f, 0.12f);
        s.v = uniform(-0.3f, 0.3f);
        s.w1 = uniform(-0.3f, 0.3f);
        s.w2 = uniform(-0.3f, 0.3f);
      }
      else if (practice && r < 0.6f) {
        s.a1 = uniform(-PI, PI);
        s.a2 = uniform(-PI, PI);
        s.w1 = uniform(-4.f, 4.f);
        s.w2 = uniform(-4.f, 4.f);
      }
      else {
        s.a1 = PI + uniform(-0.1f, 0.1f);
        s.a2 = PI + uniform(-0.1f, 0.1f);
      }
      return s;
    }

    static float run_one(net_t& net, const state_t& s) {
      auto o = observe(s);
      net.value[0].assign(o.begin(), o.end());
      net.forward(1);
      return net.value.back()[0];
    }
    float decide(const state_t& s) { return run_one(policy, s); }   // no randomness: what it knows by now

    // one small slice of learning, well under a millisecond
    void work() {
      if (updating) learn_chunk();
      else practice();
    }

    void practice() {
      net_t* nets[] = { &policy, &critic };
      for (net_t* n : nets) n->value[0].resize(OBS * CARTS);
      for (int i = 0; i < CARTS; ++i) {
        auto o = observe(cart[i]);
        for (int k = 0; k < OBS; ++k) {
          policy.value[0][k * CARTS + i] = critic.value[0][k * CARTS + i] = o[k];
          if (t < ROUND) obs[size_t(t * CARTS + i) * OBS + k] = o[k];
        }
      }
      critic.forward(CARTS);
      std::copy_n(critic.value.back().begin(), CARTS, val.begin() + t * CARTS);
      if (t == ROUND) { finish_round(); return; }
      policy.forward(CARTS);

      std::normal_distribution<float> normal;
      float std = std::exp(log_std);
      for (int i = 0; i < CARTS; ++i) {
        int n = t * CARTS + i;
        float noise = normal(rng);
        mean[n] = policy.value.back()[i];
        act[n] = mean[n] + std * noise;
        logp[n] = -0.5f * noise * noise - log_std;
        simulate(cart[i], act[n]);
        if (rng() % 200 == 0) {                    // now and then a shove, so it copes with yours
          cart[i].w1 += uniform(-1.5f, 1.5f);
          cart[i].w2 += uniform(-1.5f, 1.5f);
        }
        bool fail = failed(cart[i], task), timeout = ++age[i] >= LIMIT;
        rew[n] = fail ? 0.f : reward(cart[i], act[n]);
        round_reward += rew[n];
        round_up += balanced(cart[i]);
        done[n] = fail || timeout;
        if (done[n]) {
          // out of time is not a failure: count what was still to come
          if (!fail) rew[n] += gamma * later(cart[i]);
          cart[i] = start(true);
          age[i] = 0;
          ++attempts;
        }
      }
      steps += CARTS;
      ++t;
    }

    net_t scratch;
    float later(const state_t& s) {
      // the critic's stored values belong to the batch, so use a copy of its shape
      if (scratch.sizes != critic.sizes) scratch = critic;
      scratch.weight = critic.weight;
      scratch.bias = critic.bias;
      return run_one(scratch, s) * VALUE_SCALE;
    }

    static constexpr float VALUE_SCALE = 20.f;   // the critic's output is in units of this much reward

    void finish_round() {
      for (float& v : val) v *= VALUE_SCALE;
      for (int i = 0; i < CARTS; ++i) {
        float sum = 0;
        for (int k = ROUND; k-- > 0;) {
          int n = k * CARTS + i;
          float go = done[n] ? 0.f : 1.f;
          float surprise = rew[n] + gamma * go * val[n + CARTS] - val[n];
          sum = surprise + gamma * lambda * go * sum;
          adv[n] = sum;
          ret[n] = (sum + val[n]) / VALUE_SCALE;
        }
      }
      double m = 0, v = 0;
      for (float a : adv) m += a;
      m /= SAMPLES;
      for (float a : adv) v += (a - m) * (a - m);
      float inv = 1.f / float(std::sqrt(v / SAMPLES) + 1e-6);
      for (float& a : adv) a = float(a - m) * inv;

      reward_history.push_back(float(round_reward / SAMPLES));
      up_history.push_back(float(round_up / SAMPLES));
      round_reward = round_up = 0;
      ++rounds;
      t = epoch = chunk = 0;
      updating = true;
      begin_epoch();
    }

    void begin_epoch() {
      std::shuffle(order.begin(), order.end(), rng);
      kl = 0;
      kl_count = 0;
    }

    void learn_chunk() {
      if (chunk % CHUNKS_PER_STEP == 0) {
        policy.clear_gradients();
        critic.clear_gradients();
        log_std_grad = 0;
      }
      const int* pick = &order[size_t(chunk) * CHUNK];
      policy.value[0].resize(OBS * CHUNK);
      critic.value[0].resize(OBS * CHUNK);
      for (int b = 0; b < CHUNK; ++b) {
        const float* o = &obs[size_t(pick[b]) * OBS];
        for (int k = 0; k < OBS; ++k) policy.value[0][k * CHUNK + b] = critic.value[0][k * CHUNK + b] = o[k];
      }
      policy.forward(CHUNK);
      critic.forward(CHUNK);
      policy.delta.back().resize(CHUNK);
      critic.delta.back().resize(CHUNK);

      const float std = std::exp(log_std), scale = 1.f / (CHUNK * CHUNKS_PER_STEP);
      for (int b = 0; b < CHUNK; ++b) {
        int n = pick[b];
        float z = (act[n] - policy.value.back()[b]) / std;
        float ratio = std::exp(std::min(-0.5f * z * z - log_std - logp[n], 10.f));
        // no gain from moving further than 20% away from what was tried
        bool clipped = adv[n] > 0 ? ratio > 1.2f : ratio < 0.8f;
        float g = clipped ? 0.f : -adv[n] * ratio;
        policy.delta.back()[b] = g * z / std * scale;
        log_std_grad += g * (z * z - 1.f) * scale;
        critic.delta.back()[b] = (critic.value.back()[b] - ret[n]) * scale;
        kl += (ratio - 1.f) - std::log(ratio);
        ++kl_count;
      }
      policy.backward(CHUNK);
      critic.backward(CHUNK);

      if (++chunk % CHUNKS_PER_STEP == 0) {
        policy.adam(lr, 1.f);
        critic.adam(std::max(lr, 5e-4f), 1.f);
        log_std_grad -= 0.001f;                    // a little reward for staying curious
        log_std_m = 0.9f * log_std_m + 0.1f * log_std_grad;
        log_std_v = 0.999f * log_std_v + 0.001f * log_std_grad * log_std_grad;
        float c1 = 1.f - std::pow(0.9f, float(policy.adam_steps)), c2 = 1.f - std::pow(0.999f, float(policy.adam_steps));
        log_std = std::clamp(log_std - lr * (log_std_m / c1) / (std::sqrt(log_std_v / c2) + 1e-5f), min_log_std, 0.3f);
      }
      if (chunk * CHUNK == SAMPLES) {
        // careful steps when the behaviour changed a lot, bolder ones when it hardly did
        double change = kl / kl_count;
        if (change > 0.02) lr = std::max(lr / 1.5f, 1e-5f);
        else if (change < 0.005) lr = std::min(lr * 1.5f, 3e-3f);
        chunk = 0;
        if (++epoch == EPOCHS || change > 0.05) updating = false;
        else begin_epoch();
      }
    }
  };
}

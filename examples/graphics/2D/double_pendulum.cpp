// Double pendulum: a cart learns, while you watch, to swing two hanging rods up and keep them balanced.
// It starts out knowing nothing. 64 carts practice in the background many times faster than real time and the
// cart on screen always uses what has been learned so far. Pull the tip with the mouse to test it.
// The physics and the learning are in double_pendulum_brain.h. Everything runs on the main thread.
#include <fan/utils/utility.h>
#include <coroutine>   // for the test, has to come before import std

import std;
import fan;

#include <fan/test/test.h>
#include "double_pendulum_brain.h"

namespace dp {
  namespace gui = fan::graphics::gui;
  using fan::graphics::line;
  using fan::graphics::circle;
  using fan::graphics::rectangle;

  constexpr float VIEW_H = 900.f;
  float scale = 175.f;                           // world units per meter, the wheel zooms
  const fan::vec2 RAIL_MID(-60.f, -20.f);
  // the window brightens what it is given as if it were linear light: picked as they look, then converted
  const fan::color BG = fan::color::to_linear(fan::color::from_rgb(0x12161f));
  const fan::color BLUE = fan::color::to_linear(fan::color::from_rgb(0x4d9dff)), ORANGE = fan::color::to_linear(fan::color::from_rgb(0xff9640)),
    GREEN = fan::color::to_linear(fan::color::from_rgb(0x59d187)), GREY = fan::color::to_linear(fan::color::from_rgb(0x98a2b8)),
    RED = fan::color::to_linear(fan::color::from_rgb(0xe5484d));

  // ends_here: the text ends at the point instead of having its middle there
  void label(fan::vec2 world, const std::string& str, fan::color c, float size = 20.f, bool ends_here = false) {
    if (gloco()->get_render_settings_menu()) { return; }   // they are over all windows, also over the menu
    size *= std::max(fan::window::get_size().y / VIEW_H, 1.f) / gui::get_font_scale();
    fan::vec2 offset = 0.f;
    if (ends_here) {
      gui::font_scope_t font(size);
      offset.x = -gui::calc_text_size(str).x * 0.5f;
    }
    gui::text(str, { .color = c, .font_size = size, .pos = fan::graphics::world_to_screen(world), .offset = offset, .align = fan::graphics::align_e::center, .overlay = true });
  }

  fan::vec2 cart_point(const state_t& s) { return RAIL_MID + fan::vec2(s.x * scale, 0); }
  fan::vec2 middle_joint(const state_t& s) { return cart_point(s) + fan::vec2(std::sin(s.a1), -std::cos(s.a1)) * (LEN1 * scale); }
  fan::vec2 tip(const state_t& s) { return middle_joint(s) + fan::vec2(std::sin(s.a2), -std::cos(s.a2)) * (LEN2 * scale); }

  // a cart shown in real time
  struct actor_t {
    state_t now, before;
    float action = 0, held = 0;                  // held: seconds balanced so far

    void place(const state_t& s) { now = before = s; action = held = 0; }

    void step(trainer_t& brain, float noise, pull_t pull) {
      before = now;
      action = std::clamp(brain.decide(now) + noise, -1.f, 1.f);
      simulate(now, action, pull);
      held = balanced(now) ? held + STEP : 0.f;
    }

    state_t between(float f) const {
      state_t s = now;
      s.x = fan::math::lerp(before.x, now.x, f);
      s.a1 = fan::math::lerp(before.a1, now.a1, f);
      s.a2 = fan::math::lerp(before.a2, now.a2, f);
      return s;
    }
  };

  // the network that drives the cart, drawn live: colour = sign, brightness = how much flows through it now.
  // Only the strongest wires of each layer show, all of them were a tangle
  struct brain_view_t {
    static constexpr float LEFT = 530.f, RIGHT = 735.f, TOP = -360.f, BOTTOM = 330.f;
    std::vector<fan::graphics::line_t> wires;
    std::vector<float> glow;                     // how bright each wire is now
    std::vector<float> sorted;

    // what the network is told, in its order: the cart, then the two rods
    struct input_t { const char* name; int slot; };
    static constexpr input_t INPUTS[OBS] = {
      { "place", 0 }, { "speed", 1 }, { "lean", 2 }, { "height", 3 }, { "lean", 5 }, { "height", 6 }, { "spin", 4 }, { "spin", 7 } };
    static constexpr float INPUT_GAP = 56.f, GROUP_GAP = 46.f;

    static fan::vec2 input_node(int slot) {
      int group = slot < 2 ? 0 : slot < 5 ? 1 : 2;
      float y = (slot - (OBS - 1) * 0.5f) * INPUT_GAP + (group - 1) * GROUP_GAP;
      return fan::vec2(LEFT, (TOP + BOTTOM) * 0.5f + y);
    }

    static fan::vec2 node(const net_t& n, size_t layer, int i) {
      if (layer == 0) return input_node(INPUTS[i].slot);
      float x = LEFT + (RIGHT - LEFT) * layer / float(n.sizes.size() - 1);
      int count = n.sizes[layer];
      float gap = std::min((BOTTOM - TOP) / count, 60.f);
      return fan::vec2(x, (TOP + BOTTOM) * 0.5f + (i - (count - 1) * 0.5f) * gap);
    }

    static fan::color tint(float v) { return (v >= 0 ? BLUE : ORANGE).set_alpha(std::min(std::abs(v), 1.f)); }

    void create(const net_t& n) {
      size_t total = 0;
      for (auto& w : n.weight) total += w.size();
      wires.reserve(total);
      glow.assign(total, 0.f);
      for (size_t l = 0; l < n.weight.size(); ++l) {
        for (int o = 0; o < n.sizes[l + 1]; ++o) {
          for (int i = 0; i < n.sizes[l]; ++i) {
            wires.emplace_back(fan::graphics::line_properties_t{
              .src = fan::vec3(node(n, l, i), 1), .dst = node(n, l + 1, o), .color = fan::color(0, 0, 0, 0), .thickness = 1.f });
          }
        }
      }
    }

    // the network's values must be from a run with one sample (decide)
    void draw(const net_t& n, float dt) {
      size_t k = 0;
      float ease = std::min(dt * 8.f, 1.f);      // wires fade in and out, else they flicker as the strongest change
      for (size_t l = 0; l < n.weight.size(); ++l) {
        int in = n.sizes[l];
        auto flow = [&](size_t w) { return n.weight[l][w] * n.value[l][w % in]; };
        sorted.clear();
        for (size_t w = 0; w < n.weight[l].size(); ++w) sorted.push_back(std::abs(flow(w)));
        float least = 0;
        const size_t strongest = n.sizes[l + 1] == 1 ? 12 : 40;   // only one wire a node leads to the push
        if (sorted.size() > strongest) {
          std::nth_element(sorted.begin(), sorted.begin() + strongest, sorted.end(), std::greater<float>());
          least = sorted[strongest];
        }
        for (size_t w = 0; w < n.weight[l].size(); ++w, ++k) {
          float f = flow(w), size = std::abs(f);
          float target = size > least ? std::min(0.2f + size * 0.5f, 0.8f) : 0.f;
          glow[k] += (target - glow[k]) * ease;
          wires[k].set_color(tint(f).set_alpha(glow[k]));
        }
      }
      for (size_t l = 0; l < n.sizes.size(); ++l) {
        float r = l == 0 || l + 1 == n.sizes.size() ? 11.f : 6.f;
        for (int i = 0; i < n.sizes[l]; ++i) {
          fan::vec2 p = node(n, l, i);
          circle(fan::vec3(p, 2), r + 1.5f, GREY.set_alpha(0.5f));
          circle(fan::vec3(p, 3), r, BG);
          circle(fan::vec3(p, 4), r, tint(n.value[l][i]));
        }
      }
      for (int i = 0; i < OBS; ++i) label(node(n, 0, i) - fan::vec2(20.f, 0), INPUTS[i].name, GREY, 24.f, true);
      // the rods by their colour: which one is the upper changes as they swing
      label(input_node(0) - fan::vec2(20.f, 38.f), "Cart", fan::colors::white, 24.f, true);
      label(input_node(2) - fan::vec2(20.f, 38.f), "Blue rod", BLUE, 24.f, true);
      label(input_node(5) - fan::vec2(20.f, 38.f), "Orange rod", ORANGE, 24.f, true);
      label(node(n, n.sizes.size() - 1, 0) + fan::vec2(38.f, 0), "push", GREY, 24.f);
      label(fan::vec2((LEFT + RIGHT) * 0.5f, TOP - 26.f), "Neural network", fan::colors::white, 34.f);
    }
  };

  struct demo_t {
    static constexpr int GHOSTS = 8;
    fan::graphics::engine_t& engine;
    trainer_t brain{ task_e::swing_up, new_seed() };
    brain_view_t view;
    actor_t hero;
    std::mt19937 noise{ new_seed() };            // fan::random has no bell curve
    std::vector<actor_t> ghosts{ GHOSTS };
    fan::graphics::trail_t trail;
    fan::time::fixed_step_t clock{ STEP };
    float best = 0;
    int effort = 60;                             // percent of each frame spent learning
    bool learning = true, show_ghosts = true, pulling = false;
    int task = int(task_e::swing_up);
    double steps_per_second = 0;

    static std::uint32_t new_seed() { return std::uint32_t(fan::random::value_i64(0, 0x7fffffff)); }

    demo_t(fan::graphics::engine_t& e) : engine(e) {
      engine.get_clear_color() = BG;
      engine.set_window_name("Double pendulum");
      brain.decide(hero.now);
      view.create(brain.policy);
      trail.color = ORANGE;
      trail.thickness = 3.f;
      trail.fade_duration = 200'000'000;         // nanoseconds
      trail.max_trail_lifetime = 1'200'000'000;
      place_all();
    }

    void place_all() {
      hero.place(brain.start(false));
      for (auto& g : ghosts) g.place(brain.start(false));
      clock.reset();
    }

    void forget() {
      brain.reset(task_e(task), new_seed());
      best = 0;
      place_all();
    }

    void learn(float dt) {
      if (!learning) { steps_per_second = 0; return; }
      // real time on purpose: fan::time::now() stands still within a frame of a test
      using real = std::chrono::steady_clock;
      auto begin = real::now();
      auto budget = std::chrono::duration<double>(dt * effort / 100.f);
      uint64_t before = brain.steps;
      do { brain.work(); } while (real::now() - begin < budget);
      double now = double(brain.steps - before) / std::max(dt, 1e-4f);
      steps_per_second += (now - steps_per_second) * std::min(dt * 0.7f, 1.f);
    }

    void play(float dt, pull_t pull) {
      std::normal_distribution<float> normal;
      for (int n = clock.advance(dt); n > 0; --n) {
        hero.step(brain, 0, pull);
        best = std::max(best, hero.held);
        if (failed(hero.now, brain.task)) hero.place(brain.start(false));
        trail.set_point(fan::vec3(tip(hero.now), 12), 0.5f);
        for (auto& g : ghosts) {
          g.step(brain, normal(noise) * std::exp(brain.log_std), {});
          // back to the start after a while balanced, else there is nothing left to see
          if (failed(g.now, brain.task) || g.held > 6.f) g.place(brain.start(false));
        }
      }
    }

    float blend() const { return float(clock.accumulated / clock.step); }

    void draw_cart(const state_t& s, float alpha, float z) {
      fan::vec2 c = cart_point(s), m = middle_joint(s), t = tip(s);
      bool ghost = alpha < 1.f;
      // of a practice try only the rods: eight see-through carts were one grey smudge
      if (!ghost) rectangle(fan::vec3(c, z), fan::vec2(34.f, 16.f), GREY);
      line(fan::vec3(c, z + 1), fan::vec3(m, z + 1), BLUE.set_alpha(alpha), ghost ? 4.f : 8.f);
      line(fan::vec3(m, z + 1), fan::vec3(t, z + 1), ORANGE.set_alpha(alpha), ghost ? 4.f : 8.f);
      if (ghost) return;
      circle(fan::vec3(c, z + 2), 7.f, fan::colors::white);
      circle(fan::vec3(m, z + 2), 12.f, BLUE);
      circle(fan::vec3(t, z + 2), 14.f, ORANGE);
    }

    void draw_scene(const state_t& s, fan::vec2 mouse) {
      float reach = RAIL * scale;
      line(fan::vec3(RAIL_MID - fan::vec2(reach + 34.f, 0), 5), fan::vec3(RAIL_MID + fan::vec2(reach + 34.f, 0), 5), GREY.set_alpha(0.5f), 5.f);
      for (float side : { -1.f, 1.f }) {
        rectangle(fan::vec3(RAIL_MID + fan::vec2(side * (reach + 40.f), 0), 5), fan::vec2(5.f, 24.f), RED);
      }
      if (show_ghosts) for (auto& g : ghosts) draw_cart(g.between(blend()), 0.2f, 8);
      draw_cart(s, 1.f, 20);
      // how hard the cart is pushed
      fan::vec2 c = cart_point(s) + fan::vec2(0, 34.f);
      line(fan::vec3(c, 20), fan::vec3(c + fan::vec2(hero.action * 90.f, 0), 20), GREEN, 6.f);
      if (pulling) line(fan::vec3(tip(s), 19), fan::vec3(mouse, 19), fan::colors::white.set_alpha(0.6f), 2.f);

      std::string say = hero.held > 0.5f ? std::format("Balanced for {:.1f} s", hero.held)
        : brain.task == task_e::balance ? std::string("Balancing") : std::string("Swinging up");
      label(RAIL_MID - fan::vec2(0, 300.f), say, hero.held > 0.5f ? GREEN : GREY, 44.f);
    }

    // share of time balanced over all practice so far
    void draw_graph() {
      namespace plot = gui::plot;
      fan::vec2 ws = fan::window::get_size();
      const float high = std::max(ws.y * 0.22f, gui::get_font_size() * 7.5f);   // a graph's worth also in a low window
      const float left = std::max(ws.x * 0.2f, gui::get_font_size() * 16.5f);   // beside the panel
      gui::set_next_window_pos(fan::vec2(left, ws.y * 0.99f - high), gui::cond_once);
      gui::set_next_window_size(fan::vec2(ws.x * 0.74f - left, high), gui::cond_once);
      gui::begin("Time balanced during training");
      if (plot::begin_plot("##balanced", gui::get_content_region_avail(), plot::flags_no_legend)) {
        const auto& h = brain.up_history;
        const char* marks[] = { "0%", "50%", "100%" };
        plot::setup_axes("hours of training", "");
        plot::setup_axis_ticks(plot::axis_y1, 0, 1, 3, marks);
        const double hours_per_round = trainer_t::SAMPLES * STEP / 3600.;
        double end = std::max(h.size() * hours_per_round, 2.);
        // at most 150 points, each the average of the rounds it stands for: a long run would be all noise
        const std::size_t per_point = h.size() / 150 + 1;
        std::vector<float> xs, ys;
        for (std::size_t from = 0; from < h.size(); from += per_point) {
          std::size_t to = std::min(from + per_point, h.size());
          xs.push_back(float((from + to) * 0.5 * hours_per_round));
          ys.push_back(std::accumulate(h.begin() + from, h.begin() + to, 0.f) / (to - from));
        }
        // whole hours, at most eight of them
        double step = 1;
        for (int i = 0; end / step > 8; ++i) step *= i % 3 == 1 ? 2.5 : 2;   // 1 2 5 10 20 50
        int last = int(end / step);
        plot::setup_axis_ticks(plot::axis_x1, 0, last * step, last + 1);
        plot::setup_axes_limits(0, end, 0, 1, gui::cond_always);
        plot::plot_line("balanced", xs, ys);
        plot::end_plot();
      }
      gui::end();
    }

    void panel() {
      gui::set_next_window_pos(fan::vec2(12, 12), gui::cond_once);
      gui::begin("Double pendulum", nullptr, gui::window_flags_always_auto_resize);
      const char* tasks[] = { "Swing up and balance", "Only balance" };
      int shown = task == int(task_e::swing_up) ? 0 : 1;
      // everything ends at the same edge, and the window keeps its width while the numbers below change
      const float width = gui::get_font_size() * 14.f;
      gui::set_next_item_width(width);
      if (gui::combo("##task", &shown, tasks, 2)) {
        task = int(shown == 0 ? task_e::swing_up : task_e::balance);
        forget();
      }
      auto row = [](const char* name, const std::string& value) {
        gui::text_disabled(name);
        gui::same_line(gui::get_font_size() * 8.f);
        gui::text(value);
      };
      row("Training time", std::format("{:.1f} hours", brain.steps * STEP / 3600.));
      row("Attempts", std::format("{}", brain.attempts));
      row("Learning speed", learning ? std::format("{:.0f}x real time", std::round(steps_per_second * STEP / 50) * 50) : "paused");
      row("Longest balance", std::format("{:.1f} s", best));
      gui::checkbox("Training", &learning);
      gui::checkbox("Show training attempts", &show_ghosts);
      gui::set_next_item_width(width);
      const int least = 5, most = 85;
      gui::slider_scalar("##effort", gui::get_imgui_data_type<int>(), &effort, &least, &most, "%d%% effort");
      fan::vec2 half((width - gui::get_style().ItemSpacing.x) * 0.5f, 0);
      if (gui::button("Restart", half)) place_all();
      gui::same_line();
      if (gui::button("Reset training", half)) forget();
      gui::text_disabled("Drag: pull, wheel: zoom, Esc: settings");
      gui::end();
    }

    void frame() {
      float dt = std::clamp(float(engine.get_delta_time()), 0.f, 1.f / 30.f);
      fan::vec2 ws = fan::window::get_size();
      fan::vec2 full(VIEW_H * (ws.y > 0 ? ws.x / ws.y : 16.f / 9.f), VIEW_H);
      auto camera = engine.orthographic_render_view.camera;
      engine.camera_set_ortho(camera, fan::vec2(0, full.x), fan::vec2(0, full.y));
      engine.camera_set_zoom(camera, 1.f);
      engine.camera_set_center(camera, fan::vec3(0, 0, 0));

      if (!gui::want_io()) {
        scale = std::clamp(scale * std::pow(1.15f, std::clamp(gui::get_io().MouseWheel, -3.f, 3.f)), 45.f, 1400.f);
      }
      fan::vec2 mouse = engine.get_mouse_position(engine.orthographic_render_view);
      pulling = fan::window::is_mouse_down() && (pulling || !gui::want_io());
      pull_t pull;
      if (pulling) {
        fan::vec2 d = (mouse - tip(hero.now)) * (1.f / scale);
        pull = { std::clamp(d.x * 6.f, -4.f, 4.f), std::clamp(-d.y * 6.f, -4.f, 4.f) };
      }

      learn(dt);
      play(dt, pull);
      state_t s = hero.between(blend());
      draw_scene(s, mouse);
      draw_graph();
      brain.decide(hero.now);                    // leaves the network filled with this moment for the view
      view.draw(brain.policy, dt);
      panel();
    }
  };

  demo_t* g_demo = nullptr;                      // for the test below
}

int main() {
  fan::graphics::engine_t engine;
  dp::demo_t demo(engine);
  dp::g_demo = &demo;
  engine.loop([&] { demo.frame(); });
  return 0;
}

FAN_TEST_CASE("learns to swing up") {
  co_await t.hold(fan::key_f, 30);               // just lets time pass
  co_await t.screenshot("knows_nothing");
  for (int i = 0; i < 100 && dp::g_demo->hero.held < 5.f; ++i) co_await t.hold(fan::key_f, 60);
  t.check(dp::g_demo->hero.held >= 5.f, "balanced for 5 seconds");
  co_await t.screenshot("balanced");
}

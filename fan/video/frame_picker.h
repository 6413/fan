#pragma once

// Which of the screen's frames go out at a chosen rate. No includes: used after import std, or after <algorithm>, <cstdint>.
// While the screen gives no more frames than the rate, all of them do: a game of 60 on a 100 Hz screen comes after 10, 20
// and 20 ms, picked every 20 ms it became 50 with gaps of 10, 20 and 30. When there are more, one goes out each whole
// number of refreshes, as close to the rate as that gets: every other of 120 Hz for 60
namespace fan::graphics {
  struct frame_picker_t {
    static constexpr double room = 1.06;      // so much over the rate still counts as the rate
    static constexpr double ahead_frames = 4; // and so many frames at once

    std::uint64_t step = 0, tolerance = 0;

    // before each frame. refresh: ns between the screen's refreshes, 0 unknown. came: how many frames the screen gave so far
    void set(std::uint64_t interval, std::uint64_t refresh, std::uint64_t came, std::uint64_t now) {
      if (interval != interval_) {
        interval_ = interval;
        all_ = true;
        ahead_ = 0;
        since_ = 0;
      }
      step = interval;
      refresh_ = refresh;
      if (refresh) {
        step = (std::max<std::uint64_t>)(1, (interval + refresh / 2) / refresh) * refresh;
      }
      tolerance = (refresh ? refresh : interval / 2) / 2;
      if (!since_ || came < came_) {
        since_ = now;
        came_ = came;
      }
      else if (now - since_ >= 1'000'000'000ull) {
        if ((double)(came - came_) * interval <= (now - since_) * room) {
          all_ = true;
        }
        since_ = now;
        came_ = came;
      }
    }
    // false: too soon, a later one fits better
    bool fits(std::uint64_t at) {
      if (all_) {
        // the screen began to give more: noticed within a few frames, not at the next count
        ahead_ = last_ && at > last_ ? (std::max)(0.0, ahead_ - (at - last_) * room / interval_) : 0;
        if (ahead_ <= ahead_frames) {
          return true;
        }
        all_ = false;
        ahead_ = 0;
        due_ = last_ + step;
      }
      // the schedule more than a step ahead of the frames is wrong: from this one again
      if (due_ > at + step) {
        due_ = at;
      }
      return at + tolerance >= due_;
    }
    void taken(std::uint64_t at) {
      ahead_ += all_;
      last_ = at;
      std::int64_t off = (std::int64_t)(at - due_);
      if (all_ || !due_ || off > (std::int64_t)tolerance || off < -(std::int64_t)step) {
        // came a refresh or more late (the screen left one out): the next a step after it, not sooner to make up for it
        due_ = at + step;
        return;
      }
      // The schedule follows the middle of what comes early and late. It stayed where the first frame put it: when that
      // one was late, all others looked early
      due_ += step + off / 8;
    }

  private:
    std::uint64_t interval_ = 0, refresh_ = 0, due_ = 0, last_ = 0, since_ = 0, came_ = 0;
    double ahead_ = 0;
    bool all_ = true;
  };
}

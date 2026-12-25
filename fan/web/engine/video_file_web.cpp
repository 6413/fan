// Video files in the browser: the page plays the file itself, without sound and over and over, and gives each picture it
// shows as RGBA. mp4_demuxer_t and libav_decoder_t (codec.ixx) are made of this. Called from the program's threads, which
// may wait; the video element is the page's
#if defined(FAN_WEB_ENGINE)

#include <emscripten.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

EM_JS_DEPS(fan_web_video_file, "$UTF8ToString,$FS");

namespace {
  struct video_t {
    std::vector<std::uint8_t> picture;
    int width = 0, height = 0;
    double duration = 0;
    // pictures so far, and the one given last
    std::uint64_t shown = 0, given = 0;
    bool failed = false;
  };
  std::mutex mutex;
  std::condition_variable changed;
  std::unordered_map<int, video_t> videos;
  int next_id = 1;
}

extern "C" {
  // from the page
  EMSCRIPTEN_KEEPALIVE void fan_web_video_picture(int id, const unsigned char* data, int width, int height, double duration) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto found = videos.find(id);
      if (found == videos.end()) {
        return;
      }
      auto& video = found->second;
      video.picture.assign(data, data + (std::size_t)width * height * 4);
      video.width = width;
      video.height = height;
      video.duration = duration;
      ++video.shown;
    }
    changed.notify_all();
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_video_failed(int id) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (auto found = videos.find(id); found != videos.end()) {
        found->second.failed = true;
      }
    }
    changed.notify_all();
  }

  void fan_web_video_close(int id) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!videos.erase(id)) {
        return;
      }
    }
    MAIN_THREAD_ASYNC_EM_ASM({
      const video = Module.fanVideos?.get($0);
      if (!video) return;
      Module.fanVideos.delete($0);
      video.pause();
      URL.revokeObjectURL(video.src);
      video.removeAttribute('src');
      video.load();
    }, id);
  }

  // 0 when the browser can't play it, else it waits until there is a picture
  int fan_web_video_open(const char* path, int* width, int* height, double* duration) {
    std::error_code ec;
    std::string file = std::filesystem::absolute(path, ec).string();
    int id;
    {
      std::lock_guard<std::mutex> lock(mutex);
      id = next_id++;
      videos[id];
    }
    MAIN_THREAD_EM_ASM({
      const id = $0;
      let bytes;
      try { bytes = FS.readFile(UTF8ToString($1)); } catch { _fan_web_video_failed(id); return; }
      const video = document.createElement('video');
      (Module.fanVideos ??= new Map()).set(id, video);
      video.muted = video.loop = video.playsInline = true;
      let canvas = null;
      let memory = 0;
      const show = () => {
        if (Module.fanVideos.get(id) != video) {
          _free(memory);
          return;
        }
        // full HD is enough behind the panels: each picture is copied
        const scale = Math.min(1, 1920 / Math.max(video.videoWidth, video.videoHeight));
        const w = Math.max(2, Math.round(video.videoWidth * scale));
        const h = Math.max(2, Math.round(video.videoHeight * scale));
        if (!canvas || canvas.canvas.width != w || canvas.canvas.height != h) {
          canvas = new OffscreenCanvas(w, h).getContext('2d', { alpha: false, willReadFrequently: true });
          _free(memory);
          memory = _malloc(w * h * 4);
        }
        canvas.drawImage(video, 0, 0, w, h);
        HEAPU8.set(canvas.getImageData(0, 0, w, h).data, memory);
        _fan_web_video_picture(id, memory, w, h, video.duration || 0);
        video.requestVideoFrameCallback(show);
      };
      video.requestVideoFrameCallback(show);
      video.onerror = () => _fan_web_video_failed(id);
      video.src = URL.createObjectURL(new Blob([bytes]));
      video.play().catch(() => {});
    }, id, file.c_str());
    {
      std::unique_lock<std::mutex> lock(mutex);
      auto& video = videos[id];
      changed.wait_for(lock, std::chrono::seconds(5), [&] { return video.failed || video.shown; });
      if (video.shown) {
        *width = video.width;
        *height = video.height;
        *duration = video.duration;
        return id;
      }
    }
    fan_web_video_close(id);
    return 0;
  }

  // the next picture the page shows, or the same again when none comes for a while (the page is hidden: the caller may
  // want to stop). First its width and height, 4 bytes each
  bool fan_web_video_next(int id, std::vector<std::uint8_t>* to) {
    std::unique_lock<std::mutex> lock(mutex);
    auto found = videos.find(id);
    if (found == videos.end()) {
      return false;
    }
    auto& video = found->second;
    changed.wait_for(lock, std::chrono::milliseconds(200), [&] { return video.failed || video.shown != video.given; });
    if (video.failed) {
      return false;
    }
    video.given = video.shown;
    to->resize(8 + video.picture.size());
    std::memcpy(to->data(), &video.width, 4);
    std::memcpy(to->data() + 4, &video.height, 4);
    std::memcpy(to->data() + 8, video.picture.data(), video.picture.size());
    return true;
  }
}
#endif

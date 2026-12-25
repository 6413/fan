// libwebp's functions with the browser's own WebP, so a page does not carry a second decoder. The page's thread does it
// while the calling thread waits. Safari can't write WebP: encoding gives 0 there

#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>

#include <webp/decode.h>
#include <webp/encode.h>

#include <cstring>

namespace {
  struct job_t {
    em_proxying_ctx* ctx = nullptr;
    const uint8_t* in = nullptr;
    size_t in_size = 0;
    int width = 0, height = 0, stride = 0;
    double quality = 0;
    uint8_t* out = nullptr;
    size_t out_size = 0;
  };

  bool on_page(void (*f)(em_proxying_ctx*, void*), job_t& job) {
    if (emscripten_is_main_runtime_thread()) {
      return false; // it would wait for itself
    }
    return emscripten_proxy_sync_with_ctx(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), f, &job);
  }

  size_t encode(const uint8_t* rgba, int width, int height, int stride, double quality, uint8_t** out);
}

extern "C" {
  EMSCRIPTEN_KEEPALIVE uint8_t* fan_web_webp_memory(job_t* job, int width, int height, int size) {
    job->width = width;
    job->height = height;
    job->out_size = size;
    return job->out = (uint8_t*)std::malloc(size);
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_webp_done(job_t* job) { emscripten_proxy_finish(job->ctx); }
}

EM_JS(void, fan_web_js_webp_decode, (void* job, const uint8_t* data, int size), {
  // a copy: a Blob does not take shared memory
  createImageBitmap(new Blob([HEAPU8.slice(data, data + size)], { type: 'image/webp' }), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }).then(bitmap => {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.drawImage(bitmap, 0, 0);
    const pixels = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
    const to = _fan_web_webp_memory(job, bitmap.width, bitmap.height, pixels.length);
    if (to) HEAPU8.set(pixels, to);
    bitmap.close();
  }).catch(e => console.warn('webp: ' + e)).finally(() => _fan_web_webp_done(job));
});

// quality: 0 to 1
EM_JS(void, fan_web_js_webp_encode, (void* job, const uint8_t* data, int width, int height, int stride, double quality), {
  (async () => {
    const image = new ImageData(width, height);
    for (let y = 0; y < height; ++y) {
      image.data.set(HEAPU8.slice(data + y * stride, data + y * stride + width * 4), y * width * 4);
    }
    const canvas = new OffscreenCanvas(width, height);
    canvas.getContext('2d').putImageData(image, 0, 0);
    const blob = await canvas.convertToBlob({ type: 'image/webp', quality: quality });
    if (blob.type != 'image/webp') return;
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const to = _fan_web_webp_memory(job, width, height, bytes.length);
    if (to) HEAPU8.set(bytes, to);
  })().catch(e => console.warn('webp: ' + e)).finally(() => _fan_web_webp_done(job));
});

namespace {
  size_t encode(const uint8_t* rgba, int width, int height, int stride, double quality, uint8_t** out) {
    *out = nullptr;
    job_t job;
    job.in = rgba;
    job.width = width;
    job.height = height;
    job.stride = stride;
    job.quality = quality;
    if (!rgba || width <= 0 || height <= 0 || !on_page([](em_proxying_ctx* ctx, void* p) {
      auto& j = *(job_t*)p;
      j.ctx = ctx;
      fan_web_js_webp_encode(&j, j.in, j.width, j.height, j.stride, j.quality);
    }, job) || !job.out) {
      return 0;
    }
    *out = job.out;
    return job.out_size;
  }
}

extern "C" {
  // from the first 30 bytes, as libwebp does
  int WebPGetInfo(const uint8_t* d, size_t size, int* width, int* height) {
    if (size < 30 || std::memcmp(d, "RIFF", 4) != 0 || std::memcmp(d + 8, "WEBPVP8", 7) != 0) {
      return 0;
    }
    int w = 0, h = 0;
    if (d[15] == ' ' && d[23] == 0x9d && d[24] == 0x01 && d[25] == 0x2a) {
      w = (d[26] | d[27] << 8) & 0x3fff;
      h = (d[28] | d[29] << 8) & 0x3fff;
    }
    else if (d[15] == 'L' && d[20] == 0x2f) {
      uint32_t bits = d[21] | d[22] << 8 | d[23] << 16 | (uint32_t)d[24] << 24;
      w = (bits & 0x3fff) + 1;
      h = (bits >> 14 & 0x3fff) + 1;
    }
    else if (d[15] == 'X') {
      w = (d[24] | d[25] << 8 | d[26] << 16) + 1;
      h = (d[27] | d[28] << 8 | d[29] << 16) + 1;
    }
    if (!w || !h) {
      return 0;
    }
    if (width) *width = w;
    if (height) *height = h;
    return 1;
  }

  uint8_t* WebPDecodeRGBA(const uint8_t* data, size_t size, int* width, int* height) {
    job_t job;
    job.in = data;
    job.in_size = size;
    if (!WebPGetInfo(data, size, nullptr, nullptr) || !on_page([](em_proxying_ctx* ctx, void* p) {
      auto& j = *(job_t*)p;
      j.ctx = ctx;
      fan_web_js_webp_decode(&j, j.in, (int)j.in_size);
    }, job)) {
      return nullptr;
    }
    if (width) *width = job.width;
    if (height) *height = job.height;
    return job.out;
  }

  size_t WebPEncodeRGBA(const uint8_t* rgba, int width, int height, int stride, float quality, uint8_t** out) {
    return encode(rgba, width, height, stride, quality / 100.0, out);
  }
  // the browser's best quality is lossless in Chrome
  size_t WebPEncodeLosslessRGBA(const uint8_t* rgba, int width, int height, int stride, uint8_t** out) {
    return encode(rgba, width, height, stride, 1.0, out);
  }

  void WebPFree(void* p) { std::free(p); }
}

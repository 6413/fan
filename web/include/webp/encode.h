#pragma once
#include "decode.h"
#if defined(FAN_WEB_ENGINE)
extern "C" {
  size_t WebPEncodeRGBA(const uint8_t* rgba, int width, int height, int stride, float quality, uint8_t** out);
  size_t WebPEncodeLosslessRGBA(const uint8_t* rgba, int width, int height, int stride, uint8_t** out);
}
#else
static inline size_t WebPEncodeRGBA(const uint8_t*, int, int, int, float, uint8_t** o) { *o = NULL; return 0; }
static inline size_t WebPEncodeLosslessRGBA(const uint8_t*, int, int, int, uint8_t** o) { *o = NULL; return 0; }
#endif

#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#if defined(FAN_WEB_ENGINE)
// fan/web/engine/webp_web.cpp: the browser's own decoder
extern "C" {
  int WebPGetInfo(const uint8_t* data, size_t size, int* width, int* height);
  uint8_t* WebPDecodeRGBA(const uint8_t* data, size_t size, int* width, int* height);
  void WebPFree(void* p);
}
#else
static inline int WebPGetInfo(const uint8_t*, size_t, int*, int*) { return 0; }
static inline uint8_t* WebPDecodeRGBA(const uint8_t*, size_t, int*, int*) { return NULL; }
static inline void WebPFree(void* p) { free(p); }
#endif

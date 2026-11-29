#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
static inline int WebPGetInfo(const uint8_t*, size_t, int*, int*) { return 0; }
static inline uint8_t* WebPDecodeRGBA(const uint8_t*, size_t, int*, int*) { return NULL; }
static inline void WebPFree(void* p) { free(p); }

// The page's thread and its graphics card, for the parts of fan that need the browser itself
export module fan.web.page;

import std;
import fan.types;
import fan.types.vector;

export namespace fan::graphics {
  // the browser's objects are on the page's thread: f runs there. wait: until it has
  void on_page(std::function<void()> f, bool wait = true);
  // f(p) on the page's thread, false when it threw (noted for the debug panel, the page goes on)
  bool page_try(const char* what, void (*f)(void*), void* p);
  void* web_device();
  // a picture of the browser's (WGPUTextureView) as a VkImageView, for an image of the engine. On the page's thread
  void* web_image_view(void* view);
}

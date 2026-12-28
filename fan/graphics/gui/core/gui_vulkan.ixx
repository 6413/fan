// Draws the gui with Vulkan, and the window's pictures it is drawn on
module;

#if defined(FAN_2D)
#include <stdint.h>
#include <vulkan/vulkan.h>
#endif

export module fan.graphics.gui.vulkan;

import std;

#if defined(FAN_2D)

import fan.graphics.gui.core;

export namespace fan::graphics::gui::core {

  struct vulkan_info_t {
    VkPhysicalDevice physical_device;
    VkDevice device;
    uint32_t queue_family;
    VkQueue queue;
    VkDescriptorPool descriptor_pool; // one can be freed again, a combined image and sampler for each picture
    VkRenderPass render_pass;
    uint32_t image_count; // of the window
    VkSampleCountFlagBits samples;
    void (*check)(int result);
  };

  void vulkan_set_dual_source(bool supported); // first: the gpu can blend each colour by itself
  bool vulkan_has_subpixel_text();
  void vulkan_set_subpixel_atlas(bool enabled); // the letters are drawn for it
  void vulkan_init(const vulkan_info_t& info);
  bool vulkan_ready();
  void vulkan_shutdown();
  void vulkan_new_frame();
  void vulkan_render(draw_data_t* data, VkCommandBuffer commands);
  // a picture for the gui, as its ImTextureID
  VkDescriptorSet vulkan_add_texture(VkSampler sampler, VkImageView view, VkImageLayout layout);
  void vulkan_remove_texture(VkDescriptorSet set);

  // the window's own pictures
  struct vulkan_window_t {
    struct frame_t {
      VkImage image;
      VkImageView view;
      VkFramebuffer framebuffer;
    };

    int width = 0, height = 0;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSurfaceFormatKHR surface_format = {};
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    bool clear_enable = true;
    uint32_t frame_index = 0, image_count = 0;
    vector_t<frame_t> frames;
  };
  int vulkan_min_images(VkPresentModeKHR mode);
  void vulkan_make_window(VkPhysicalDevice gpu, VkDevice device, vulkan_window_t* window, int width, int height,
    uint32_t min_images, void (*check)(int)); // again when it changed
  void vulkan_destroy_window(VkInstance instance, VkDevice device, vulkan_window_t* window);

}

#endif

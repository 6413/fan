// Draws the gui with Vulkan, and the window's pictures it is drawn on
module;

#if defined(FAN_2D)
#include <stdint.h>
#include <vulkan/vulkan.h>
#endif

export module fan.graphics.gui.vulkan;

#if defined(FAN_2D)

import fan.graphics.gui.core;

export {

struct GuiVulkanInfo
{
    VkPhysicalDevice      PhysicalDevice;
    VkDevice              Device;
    uint32_t              QueueFamily;
    VkQueue               Queue;
    VkDescriptorPool      DescriptorPool;      // one can be freed again, a combined image and sampler for each picture
    VkRenderPass          RenderPass;
    uint32_t              ImageCount;          // of the window
    VkSampleCountFlagBits Samples;
    void                  (*Check)(int result);
};

void GuiVulkanSetDualSource(bool supported);   // first: the gpu can blend each colour by itself
bool GuiVulkanHasSubpixelText();
void GuiVulkanSetSubpixelAtlas(bool enabled);  // the letters are drawn for it
void GuiVulkanInit(const GuiVulkanInfo& info);
bool GuiVulkanReady();
void GuiVulkanShutdown();
void GuiVulkanNewFrame();
void GuiVulkanRender(ImDrawData* data, VkCommandBuffer commands);
// a picture for the gui, as its ImTextureID
VkDescriptorSet GuiVulkanAddTexture(VkSampler sampler, VkImageView view, VkImageLayout layout);
void GuiVulkanRemoveTexture(VkDescriptorSet set);

// the window's own pictures
struct GuiVulkanWindow
{
    struct Frame { VkImage Image; VkImageView View; VkFramebuffer Framebuffer; };

    int                Width = 0, Height = 0;
    VkSwapchainKHR     Swapchain = VK_NULL_HANDLE;
    VkSurfaceKHR       Surface = VK_NULL_HANDLE;
    VkSurfaceFormatKHR SurfaceFormat = {};
    VkPresentModeKHR   PresentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkRenderPass       RenderPass = VK_NULL_HANDLE;
    bool               ClearEnable = true;
    uint32_t           FrameIndex = 0, ImageCount = 0;
    ImVector<Frame>    Frames;
};
int  GuiVulkanMinImages(VkPresentModeKHR mode);
void GuiVulkanMakeWindow(VkPhysicalDevice gpu, VkDevice device, GuiVulkanWindow* window, int width, int height, uint32_t min_images, void (*check)(int)); // again when it changed
void GuiVulkanDestroyWindow(VkInstance instance, VkDevice device, GuiVulkanWindow* window);

}

#endif

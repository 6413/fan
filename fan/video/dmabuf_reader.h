// Linux: reads the desktop's GPU frames (DMA-BUF, from GNOME's screen share) with Vulkan, for WITCH's
// MD_SCR_dmabuf_reader_t. Without it GNOME copies every frame from the graphics card into memory itself, on the thread
// that draws the whole desktop, and everything on the screen slowed down while sharing. Here GNOME only blits into a
// GPU buffer, and the copy to memory is this program's, on the capture thread.
//
// A Vulkan device of its own: everything here runs on the capture thread, and the renderer's queue is not shared
// with another thread. Included in screen.ixx's global module fragment: C headers and plain code only
#pragma once

#if !defined(_WIN32)

#include <vulkan/vulkan.h>
#include <sys/stat.h>
#include <unistd.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

namespace fan_dmabuf {

  struct import_t {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    dev_t device = 0;
    ino_t inode = 0;
    uint64_t modifier = 0;
    uint32_t offset = 0, stride = 0, width = 0, height = 0;
    uint64_t last_use = 0;
  };

  struct reader_t {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    // where the picture is copied to, read by the CPU
    VkBuffer host = VK_NULL_HANDLE;
    VkDeviceMemory host_memory = VK_NULL_HANDLE;
    void* host_mapped = nullptr;
    VkDeviceSize host_size = 0;
    bool host_coherent = false;
    PFN_vkGetMemoryFdPropertiesKHR get_fd_properties = nullptr;
    bool tried = false;
    // the stream's buffers, imported once each (GNOME cycles a few)
    import_t imports[8];
    uint64_t uses = 0;
  };

  inline reader_t g_reader;

  inline bool has_extension(VkPhysicalDevice physical, const char* name) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
    VkExtensionProperties list[512];
    if (count > 512) {
      count = 512;
    }
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, list);
    for (uint32_t i = 0; i < count; ++i) {
      if (strcmp(list[i].extensionName, name) == 0) {
        return true;
      }
    }
    return false;
  }

  inline const char* const device_extensions[] = {
    VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
    VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
  };

  inline void destroy_import(reader_t& r, import_t& im) {
    if (im.image) {
      vkDestroyImage(r.device, im.image, nullptr);
    }
    if (im.memory) {
      vkFreeMemory(r.device, im.memory, nullptr);
    }
    im = import_t{};
  }

  inline void reset() {
    reader_t& r = g_reader;
    if (!r.device) {
      return;
    }
    vkDeviceWaitIdle(r.device);
    for (auto& im : r.imports) {
      destroy_import(r, im);
    }
  }

  // the whole device, when the capture closes
  inline void destroy() {
    reader_t& r = g_reader;
    reset();
    if (r.device) {
      if (r.host_mapped) {
        vkUnmapMemory(r.device, r.host_memory);
      }
      if (r.host) {
        vkDestroyBuffer(r.device, r.host, nullptr);
      }
      if (r.host_memory) {
        vkFreeMemory(r.device, r.host_memory, nullptr);
      }
      if (r.fence) {
        vkDestroyFence(r.device, r.fence, nullptr);
      }
      if (r.pool) {
        vkDestroyCommandPool(r.device, r.pool, nullptr);
      }
      vkDestroyDevice(r.device, nullptr);
    }
    if (r.instance) {
      vkDestroyInstance(r.instance, nullptr);
    }
    r = reader_t{};
  }

  // made at the first use, once per capture. False when no GPU here can import DMA-BUF pictures
  inline bool init() {
    reader_t& r = g_reader;
    if (r.device) {
      return true;
    }
    if (r.tried) {
      return false;
    }
    r.tried = true;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "screen capture";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    if (vkCreateInstance(&instance_info, nullptr, &r.instance) != VK_SUCCESS) {
      r.instance = VK_NULL_HANDLE;
      return false;
    }

    // a GPU that can import them, a separate card before a built-in one (it usually draws the desktop)
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(r.instance, &count, nullptr);
    VkPhysicalDevice list[16];
    if (count > 16) {
      count = 16;
    }
    vkEnumeratePhysicalDevices(r.instance, &count, list);
    int best = -1;
    for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceProperties properties;
      vkGetPhysicalDeviceProperties(list[i], &properties);
      if (properties.apiVersion < VK_API_VERSION_1_2) {
        continue;
      }
      bool ok = true;
      for (const char* name : device_extensions) {
        ok = ok && has_extension(list[i], name);
      }
      if (!ok) {
        continue;
      }
      if (best < 0 || properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        best = (int)i;
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
          break;
        }
      }
    }
    if (best < 0) {
      destroy();
      r.tried = true;
      return false;
    }
    r.physical = list[best];

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(r.physical, &family_count, nullptr);
    VkQueueFamilyProperties families[32];
    if (family_count > 32) {
      family_count = 32;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(r.physical, &family_count, families);
    bool found = false;
    for (uint32_t i = 0; i < family_count && !found; ++i) {
      if (families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
        r.family = i;
        found = true;
      }
    }
    float priority = 1.f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = r.family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = (uint32_t)(sizeof(device_extensions) / sizeof(device_extensions[0]));
    device_info.ppEnabledExtensionNames = device_extensions;
    if (!found || vkCreateDevice(r.physical, &device_info, nullptr, &r.device) != VK_SUCCESS) {
      r.device = VK_NULL_HANDLE;
      destroy();
      r.tried = true;
      return false;
    }
    vkGetDeviceQueue(r.device, r.family, 0, &r.queue);
    r.get_fd_properties = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(r.device, "vkGetMemoryFdPropertiesKHR");

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = r.family;
    VkCommandBufferAllocateInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_info.commandBufferCount = 1;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (!r.get_fd_properties ||
      vkCreateCommandPool(r.device, &pool_info, nullptr, &r.pool) != VK_SUCCESS ||
      (cmd_info.commandPool = r.pool, vkAllocateCommandBuffers(r.device, &cmd_info, &r.cmd) != VK_SUCCESS) ||
      vkCreateFence(r.device, &fence_info, nullptr, &r.fence) != VK_SUCCESS) {
      destroy();
      r.tried = true;
      return false;
    }
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(r.physical, &properties);
    printf("capture: GPU frames are read on %s\n", properties.deviceName);
    return true;
  }

  // B8G8R8A8 layouts that import as one plane and can be copied from
  inline int modifiers(uint64_t* out, int max) {
    if (!init()) {
      return 0;
    }
    reader_t& r = g_reader;
    VkDrmFormatModifierPropertiesEXT props[64];
    VkDrmFormatModifierPropertiesListEXT list{VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT};
    VkFormatProperties2 format{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    format.pNext = &list;
    vkGetPhysicalDeviceFormatProperties2(r.physical, VK_FORMAT_B8G8R8A8_UNORM, &format);
    if (list.drmFormatModifierCount > 64) {
      list.drmFormatModifierCount = 64;
    }
    list.pDrmFormatModifierProperties = props;
    vkGetPhysicalDeviceFormatProperties2(r.physical, VK_FORMAT_B8G8R8A8_UNORM, &format);

    int n = 0;
    for (uint32_t i = 0; i < list.drmFormatModifierCount && n < max; ++i) {
      if (props[i].drmFormatModifierPlaneCount != 1 ||
        !(props[i].drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT)) {
        continue;
      }
      VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT};
      modifier_info.drmFormatModifier = props[i].drmFormatModifier;
      modifier_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      VkPhysicalDeviceExternalImageFormatInfo external_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};
      external_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      external_info.pNext = &modifier_info;
      VkPhysicalDeviceImageFormatInfo2 image_info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
      image_info.pNext = &external_info;
      image_info.format = VK_FORMAT_B8G8R8A8_UNORM;
      image_info.type = VK_IMAGE_TYPE_2D;
      image_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
      image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      VkExternalImageFormatProperties external_props{VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
      VkImageFormatProperties2 image_props{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
      image_props.pNext = &external_props;
      if (vkGetPhysicalDeviceImageFormatProperties2(r.physical, &image_info, &image_props) != VK_SUCCESS ||
        !(external_props.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
        continue;
      }
      out[n++] = props[i].drmFormatModifier;
    }
    if (n == 0) {
      printf("capture: this GPU can't import the desktop's GPU frames, they come through memory\n");
    }
    return n;
  }

  inline uint32_t memory_type(reader_t& r, uint32_t bits, VkMemoryPropertyFlags wanted) {
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(r.physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted) {
        return i;
      }
    }
    return UINT32_MAX;
  }

  inline bool ensure_host(reader_t& r, VkDeviceSize size) {
    if (r.host && r.host_size >= size) {
      return true;
    }
    if (r.host_mapped) {
      vkUnmapMemory(r.device, r.host_memory);
      r.host_mapped = nullptr;
    }
    if (r.host) {
      vkDestroyBuffer(r.device, r.host, nullptr);
      r.host = VK_NULL_HANDLE;
    }
    if (r.host_memory) {
      vkFreeMemory(r.device, r.host_memory, nullptr);
      r.host_memory = VK_NULL_HANDLE;
    }
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(r.device, &buffer_info, nullptr, &r.host) != VK_SUCCESS) {
      r.host = VK_NULL_HANDLE;
      return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(r.device, r.host, &req);
    // cached memory reads fast from the CPU; it may need an invalidate (not coherent)
    uint32_t type = memory_type(r, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (type == UINT32_MAX) {
      type = memory_type(r, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (type == UINT32_MAX) {
      return false;
    }
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(r.physical, &memory);
    r.host_coherent = (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    if (vkAllocateMemory(r.device, &alloc, nullptr, &r.host_memory) != VK_SUCCESS) {
      r.host_memory = VK_NULL_HANDLE;
      return false;
    }
    if (vkBindBufferMemory(r.device, r.host, r.host_memory, 0) != VK_SUCCESS ||
      vkMapMemory(r.device, r.host_memory, 0, VK_WHOLE_SIZE, 0, &r.host_mapped) != VK_SUCCESS) {
      r.host_mapped = nullptr;
      return false;
    }
    r.host_size = size;
    return true;
  }

  // the buffer behind fd as an image, imported once; a closed fd's number can come back for another buffer, the
  // file's inode tells them apart
  inline import_t* find_import(reader_t& r, int fd, uint32_t offset, uint32_t stride, uint64_t modifier, uint32_t width, uint32_t height) {
    struct stat info;
    if (fstat(fd, &info) != 0) {
      return nullptr;
    }
    import_t* oldest = &r.imports[0];
    for (auto& im : r.imports) {
      if (im.image && im.device == info.st_dev && im.inode == info.st_ino && im.modifier == modifier &&
        im.offset == offset && im.stride == stride && im.width == width && im.height == height) {
        im.last_use = ++r.uses;
        return &im;
      }
      if (!im.image || im.last_use < oldest->last_use) {
        oldest = &im;
      }
    }
    destroy_import(r, *oldest);
    import_t& im = *oldest;

    VkSubresourceLayout plane{};
    plane.offset = offset;
    plane.rowPitch = stride;
    VkImageDrmFormatModifierExplicitCreateInfoEXT modifier_info{VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT};
    modifier_info.drmFormatModifier = modifier;
    modifier_info.drmFormatModifierPlaneCount = 1;
    modifier_info.pPlaneLayouts = &plane;
    VkExternalMemoryImageCreateInfo external_info{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    external_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    external_info.pNext = &modifier_info;
    VkImageCreateInfo image_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image_info.pNext = &external_info;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_B8G8R8A8_UNORM;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(r.device, &image_info, nullptr, &im.image) != VK_SUCCESS) {
      im.image = VK_NULL_HANDLE;
      return nullptr;
    }

    VkMemoryFdPropertiesKHR fd_props{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (r.get_fd_properties(r.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fd_props) != VK_SUCCESS) {
      destroy_import(r, im);
      return nullptr;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(r.device, im.image, &req);
    uint32_t bits = req.memoryTypeBits & fd_props.memoryTypeBits;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < 32; ++i) {
      if (bits & (1u << i)) {
        type = i;
        break;
      }
    }
    // Vulkan owns the fd it imports: a copy, PipeWire keeps its own
    int copy = type == UINT32_MAX ? -1 : dup(fd);
    if (copy < 0) {
      destroy_import(r, im);
      return nullptr;
    }
    off_t file_size = lseek(fd, 0, SEEK_END);
    lseek(fd, 0, SEEK_SET);
    VkImportMemoryFdInfoKHR import_info{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    import_info.fd = copy;
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = im.image;
    import_info.pNext = &dedicated;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.pNext = &import_info;
    alloc.allocationSize = (file_size > 0 && (VkDeviceSize)file_size >= req.size) ? (VkDeviceSize)file_size : req.size;
    alloc.memoryTypeIndex = type;
    if (vkAllocateMemory(r.device, &alloc, nullptr, &im.memory) != VK_SUCCESS) {
      close(copy);
      im.memory = VK_NULL_HANDLE;
      destroy_import(r, im);
      return nullptr;
    }
    if (vkBindImageMemory(r.device, im.image, im.memory, 0) != VK_SUCCESS) {
      destroy_import(r, im);
      return nullptr;
    }
    im.device = info.st_dev;
    im.inode = info.st_ino;
    im.modifier = modifier;
    im.offset = offset;
    im.stride = stride;
    im.width = width;
    im.height = height;
    im.last_use = ++r.uses;
    return &im;
  }

  inline int read(int fd, uint32_t offset, uint32_t stride, uint64_t modifier, uint32_t width, uint32_t height,
    uint8_t* dst, uint32_t dst_stride) {
    reader_t& r = g_reader;
    if (!init() || width == 0 || height == 0) {
      return 0;
    }
    VkDeviceSize size = (VkDeviceSize)width * height * 4;
    import_t* im = find_import(r, fd, offset, stride, modifier, width, height);
    if (!im || !ensure_host(r, size)) {
      return 0;
    }
    // the desktop's drawing into the buffer has finished (its fence; a DMA-BUF is readable then)
    pollfd wait{fd, POLLIN, 0};
    poll(&wait, 1, 50);

    vkResetFences(r.device, 1, &r.fence);
    vkResetCommandBuffer(r.cmd, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(r.cmd, &begin);
    // taken over from outside this device with its contents kept, and given back after
    VkImageMemoryBarrier acquire{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    acquire.srcAccessMask = 0;
    acquire.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    acquire.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    acquire.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    acquire.dstQueueFamilyIndex = r.family;
    acquire.image = im->image;
    acquire.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(r.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &acquire);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(r.cmd, im->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, r.host, 1, &region);
    VkImageMemoryBarrier release = acquire;
    release.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    release.dstAccessMask = 0;
    release.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    release.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    release.srcQueueFamilyIndex = r.family;
    release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    VkBufferMemoryBarrier to_host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_host.buffer = r.host;
    to_host.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(r.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
      0, 0, nullptr, 1, &to_host, 1, &release);
    vkEndCommandBuffer(r.cmd);

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &r.cmd;
    if (vkQueueSubmit(r.queue, 1, &submit, r.fence) != VK_SUCCESS ||
      vkWaitForFences(r.device, 1, &r.fence, VK_TRUE, 200000000ull) != VK_SUCCESS) {
      return 0;
    }
    if (!r.host_coherent) {
      VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = r.host_memory;
      range.size = VK_WHOLE_SIZE;
      vkInvalidateMappedMemoryRanges(r.device, 1, &range);
    }
    const uint8_t* src = (const uint8_t*)r.host_mapped;
    uint32_t row = width * 4;
    if (dst_stride == row) {
      memcpy(dst, src, (size_t)row * height);
    }
    else {
      for (uint32_t y = 0; y < height; ++y) {
        memcpy(dst + (size_t)y * dst_stride, src + (size_t)y * row, row < dst_stride ? row : dst_stride);
      }
    }
    return 1;
  }

}

#endif

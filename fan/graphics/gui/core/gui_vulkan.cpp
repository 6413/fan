module;

#if defined(FAN_2D)
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "gui_shaders.h"
#endif

module fan.graphics.gui.vulkan;

import std;

#if defined(FAN_2D)

import fan.graphics.gui.core;

namespace fan::graphics::gui::core {

  //------------------------------------------------------- the state

  struct buffer_t {
    VkBuffer handle;
    VkDeviceMemory memory;
    VkDeviceSize size;
  };
  // what the gpu may still read while the next frame is made
  struct ring_frame_t {
    buffer_t shapes, letters;
    VkCommandPool pool;
    VkCommandBuffer upload;
  };
  static struct vulkan_state_t {
    vulkan_info_t info;
    bool ready;
    VkSampler sampler;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipeline, subpixel; // Subpixel: each colour blended by its own coverage
    VkImage atlas;
    VkDeviceMemory atlas_memory;
    VkImageView atlas_view;
    VkDescriptorSet atlas_set;
    int atlas_height;
    uint32_t now;
  } v;
  static vector_t<ring_frame_t> ring;
  static bool dual_source = false, subpixel_atlas = false;

  static void check(VkResult result) {
    if (result != VK_SUCCESS && v.info.check) { v.info.check(result); }
  }

  static uint32_t memory_type(VkMemoryPropertyFlags wanted, uint32_t bits) {
    VkPhysicalDeviceMemoryProperties has;
    vkGetPhysicalDeviceMemoryProperties(v.info.physical_device, &has);
    for (uint32_t i = 0; i < has.memoryTypeCount; i++) {
      if ((bits & (1u << i)) && (has.memoryTypes[i].propertyFlags & wanted) == wanted) { return i; }
    }
    return 0;
  }
  static VkDeviceMemory allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags wanted) {
    VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    info.allocationSize = need.size;
    info.memoryTypeIndex = memory_type(wanted, need.memoryTypeBits);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    check(vkAllocateMemory(v.info.device, &info, NULL, &memory));
    return memory;
  }

  static void free_buffer(buffer_t& b) {
    vkDestroyBuffer(v.info.device, b.handle, NULL);
    vkFreeMemory(v.info.device, b.memory, NULL);
    b = {};
  }
  // at least that large, open for writing. Close it after
  static void* open_buffer(buffer_t& b, VkDeviceSize size, VkBufferUsageFlags usage) {
    if (b.size < size) {
      free_buffer(b);
      VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      info.size = b.size = max_of<VkDeviceSize>(size + size / 2, 1024 * 64);
      info.usage = usage;
      check(vkCreateBuffer(v.info.device, &info, NULL, &b.handle));
      VkMemoryRequirements need;
      vkGetBufferMemoryRequirements(v.info.device, b.handle, &need);
      b.memory = allocate(need, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      check(vkBindBufferMemory(v.info.device, b.handle, b.memory, 0));
    }
    void* to = NULL;
    check(vkMapMemory(v.info.device, b.memory, 0, VK_WHOLE_SIZE, 0, &to));
    return to;
  }
  static void close_buffer(buffer_t& b) { vkUnmapMemory(v.info.device, b.memory); }

  //------------------------------------------------------- pictures

  static void write_set(VkDescriptorSet set, VkSampler sampler, VkImageView view, VkImageLayout layout) {
    const VkDescriptorImageInfo image = {sampler, view, layout};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(v.info.device, 1, &write, 0, NULL);
  }
  VkDescriptorSet vulkan_add_texture(VkSampler sampler, VkImageView view, VkImageLayout layout) {
    VkDescriptorSetAllocateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = v.info.descriptor_pool;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &v.set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    check(vkAllocateDescriptorSets(v.info.device, &info, &set));
    if (set) { write_set(set, sampler, view, layout); }
    return set;
  }
  void vulkan_remove_texture(VkDescriptorSet set) {
    if (v.ready && set) { vkFreeDescriptorSets(v.info.device, v.info.descriptor_pool, 1, &set); }
  }

  static void free_atlas() {
    vkDestroyImageView(v.info.device, v.atlas_view, NULL);
    vkDestroyImage(v.info.device, v.atlas, NULL);
    vkFreeMemory(v.info.device, v.atlas_memory, NULL);
  }
  static void make_atlas(int height) {
    if (v.atlas) {
      vkQueueWaitIdle(v.info.queue);
      free_atlas();
    }
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = {(uint32_t)font_atlas_t::width, (uint32_t)height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    check(vkCreateImage(v.info.device, &info, NULL, &v.atlas));
    VkMemoryRequirements need;
    vkGetImageMemoryRequirements(v.info.device, v.atlas, &need);
    v.atlas_memory = allocate(need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkBindImageMemory(v.info.device, v.atlas, v.atlas_memory, 0));
    VkImageViewCreateInfo view = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = v.atlas;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = info.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(v.info.device, &view, NULL, &v.atlas_view));
    // the same set: this frame's shapes already say it
    if (v.atlas_set) { write_set(v.atlas_set, v.sampler, v.atlas_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); }
    else { v.atlas_set = vulkan_add_texture(v.sampler, v.atlas_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); }
    v.atlas_height = height;
  }

  // the letters that are new. The picture is made again when it grew
  static void upload_letters(ring_frame_t& frame) {
    font_atlas_t* atlas = get_io().Fonts;
    const bool grown = atlas->height != v.atlas_height;
    if (atlas->height == 0 || (!grown && atlas->dirty_max_x <= atlas->dirty_min_x)) { return; }
    if (grown) {
      make_atlas(atlas->height);
      atlas->dirty_min_x = atlas->dirty_min_y = 0;
      atlas->dirty_max_x = font_atlas_t::width;
      atlas->dirty_max_y = atlas->height;
    }
    const int x = atlas->dirty_min_x, y = atlas->dirty_min_y, width = atlas->dirty_max_x - x, height = atlas->dirty_max_y - y;
    std::uint32_t* to =
      (std::uint32_t*)open_buffer(frame.letters, (VkDeviceSize)width * height * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    for (int row = 0; row < height; row++) {
      memcpy(to + (size_t)row * width, atlas->pixels + (size_t)(y + row) * font_atlas_t::width + x, (size_t)width * 4);
    }
    close_buffer(frame.letters);

    if (!frame.pool) {
      VkCommandPoolCreateInfo info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      info.queueFamilyIndex = v.info.queue_family;
      check(vkCreateCommandPool(v.info.device, &info, NULL, &frame.pool));
      VkCommandBufferAllocateInfo one = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      one.commandPool = frame.pool;
      one.commandBufferCount = 1;
      check(vkAllocateCommandBuffers(v.info.device, &one, &frame.upload));
    }
    check(vkResetCommandPool(v.info.device, frame.pool, 0));
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(frame.upload, &begin));
    VkImageMemoryBarrier wait = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    wait.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    wait.oldLayout = grown ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    wait.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    wait.srcQueueFamilyIndex = wait.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    wait.image = v.atlas;
    wait.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(
      frame.upload, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &wait);
    VkBufferImageCopy copy = {};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset = {x, y, 0};
    copy.imageExtent = {(uint32_t)width, (uint32_t)height, 1};
    vkCmdCopyBufferToImage(frame.upload, frame.letters.handle, v.atlas, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    wait.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    wait.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    wait.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    wait.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(
      frame.upload, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &wait);
    check(vkEndCommandBuffer(frame.upload));
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.upload;
    check(vkQueueSubmit(v.info.queue, 1, &submit, VK_NULL_HANDLE));
    atlas->dirty_min_x = atlas->dirty_min_y = atlas->dirty_max_x = atlas->dirty_max_y = 0;
  }

  //------------------------------------------------------- start and end

  static VkShaderModule make_shader(const void* code, size_t size) {
    VkShaderModuleCreateInfo info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = size;
    info.pCode = (const uint32_t*)code;
    VkShaderModule shader = VK_NULL_HANDLE;
    check(vkCreateShaderModule(v.info.device, &info, NULL, &shader));
    return shader;
  }

  static VkPipeline make_pipeline(VkShaderModule vertex, VkShaderModule fragment, bool subpixel) {
    VkPipelineShaderStageCreateInfo stages[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[0].pName = stages[1].pName = "main";

    const VkVertexInputBindingDescription shape = {0, sizeof(draw_shape_t), VK_VERTEX_INPUT_RATE_INSTANCE};
    VkVertexInputAttributeDescription parts[4];
    for (uint32_t i = 0; i < 4; i++) {
      parts[i] = {i, 0, i < 3 ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R32G32B32A32_UINT, i * 16};
    }
    VkPipelineVertexInputStateCreateInfo input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = 1;
    input.pVertexBindingDescriptions = &shape;
    input.vertexAttributeDescriptionCount = 4;
    input.pVertexAttributeDescriptions = parts;
    VkPipelineInputAssemblyStateCreateInfo corners = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    corners.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo viewport = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo samples = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = v.info.samples ? v.info.samples : VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};

    VkPipelineColorBlendAttachmentState blend = {};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = subpixel ? VK_BLEND_FACTOR_SRC1_COLOR : VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstColorBlendFactor = subpixel ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blends = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blends.attachmentCount = 1;
    blends.pAttachments = &blend;
    const VkDynamicState changing[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = changing;

    VkGraphicsPipelineCreateInfo info = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &corners;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blends;
    info.pDynamicState = &dynamic;
    info.layout = v.layout;
    info.renderPass = v.info.render_pass;
    VkPipeline pipeline = VK_NULL_HANDLE;
    check(vkCreateGraphicsPipelines(v.info.device, VK_NULL_HANDLE, 1, &info, NULL, &pipeline));
    return pipeline;
  }

  void vulkan_set_dual_source(bool supported) { dual_source = supported; }
  void vulkan_set_subpixel_atlas(bool enabled) {
    subpixel_atlas = enabled;
    set_text_subpixel(enabled);
  }
  bool vulkan_has_subpixel_text() { return v.ready ? v.subpixel != VK_NULL_HANDLE : dual_source; }
  bool vulkan_ready() { return v.ready; }

  void vulkan_init(const vulkan_info_t& info) {
    v = {};
    v.info = info;
    v.ready = true;

    VkSamplerCreateInfo sampler = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    check(vkCreateSampler(info.device, &sampler, NULL, &v.sampler));

    const VkDescriptorSetLayoutBinding picture = {
      0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo set = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set.bindingCount = 1;
    set.pBindings = &picture;
    check(vkCreateDescriptorSetLayout(info.device, &set, NULL, &v.set_layout));

    const VkPushConstantRange place = {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 4};
    VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &v.set_layout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &place;
    check(vkCreatePipelineLayout(info.device, &layout, NULL, &v.layout));

    const VkShaderModule vertex = make_shader(gui_vertex_spv, sizeof(gui_vertex_spv));
    const VkShaderModule fragment = make_shader(gui_fragment_spv, sizeof(gui_fragment_spv));
    v.pipeline = make_pipeline(vertex, fragment, false);
    if (dual_source) {
      const VkShaderModule subpixel = make_shader(gui_fragment_subpixel_spv, sizeof(gui_fragment_subpixel_spv));
      v.subpixel = make_pipeline(vertex, subpixel, true);
      vkDestroyShaderModule(info.device, subpixel, NULL);
    }
    vkDestroyShaderModule(info.device, fragment, NULL);
    vkDestroyShaderModule(info.device, vertex, NULL);

    ring.resize((int)info.image_count);
    memset((void*)ring.data, 0, ring.size_in_bytes());
  }

  void vulkan_shutdown() {
    if (!v.ready) { return; }
    const VkDevice device = v.info.device;
    vkDeviceWaitIdle(device);
    for (ring_frame_t& frame : ring) {
      free_buffer(frame.shapes);
      free_buffer(frame.letters);
      vkDestroyCommandPool(device, frame.pool, NULL);
    }
    ring.clear();
    vulkan_remove_texture(v.atlas_set);
    get_io().Fonts->set_tex_id(0);
    free_atlas();
    vkDestroySampler(device, v.sampler, NULL);
    vkDestroyPipeline(device, v.pipeline, NULL);
    vkDestroyPipeline(device, v.subpixel, NULL);
    vkDestroyPipelineLayout(device, v.layout, NULL);
    vkDestroyDescriptorSetLayout(device, v.set_layout, NULL);
    v = {};
  }

  void vulkan_new_frame() {
    // what the shapes name before the first letter was drawn: an empty picture
    if (!v.atlas_set) {
      make_atlas(1);
      get_io().Fonts->set_tex_id((texture_id_t)v.atlas_set);
    }
  }

  //------------------------------------------------------- a frame

  static void set_state(draw_data_t* data, VkCommandBuffer commands, const ring_frame_t& frame, float width, float height) {
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, subpixel_atlas && v.subpixel ? v.subpixel : v.pipeline);
    if (data->total_shapes > 0) {
      const VkDeviceSize from = 0;
      vkCmdBindVertexBuffers(commands, 0, 1, &frame.shapes.handle, &from);
    }
    const VkViewport viewport = {0.0f, 0.0f, width, height, 0.0f, 1.0f};
    vkCmdSetViewport(commands, 0, 1, &viewport);
    const float x = 2.0f / data->DisplaySize.x, y = 2.0f / data->DisplaySize.y;
    const float place[4] = {x, y, -1.0f - data->display_pos.x * x, -1.0f - data->display_pos.y * y};
    vkCmdPushConstants(commands, v.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(place), place);
  }

  void vulkan_render(draw_data_t* data, VkCommandBuffer commands) {
    const float width = trunc(data->DisplaySize.x * data->framebuffer_scale.x),
                height = trunc(data->DisplaySize.y * data->framebuffer_scale.y);
    if (width <= 0 || height <= 0) { return; }
    v.now = (v.now + 1) % (uint32_t)ring.size;
    ring_frame_t& frame = ring[(int)v.now];
    upload_letters(frame);

    if (data->total_shapes > 0) {
      draw_shape_t* to = (draw_shape_t*)open_buffer(
        frame.shapes, (VkDeviceSize)data->total_shapes * sizeof(draw_shape_t), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
      for (const draw_list_t* list : data->cmd_lists) {
        copy_shapes(to, list, data);
        to += list->shapes.size;
      }
      close_buffer(frame.shapes);
    }
    set_state(data, commands, frame, width, height);

    uint32_t first = 0;
    VkDescriptorSet bound = VK_NULL_HANDLE;
    for (const draw_list_t* list : data->cmd_lists) {
      for (const draw_cmd_t& cmd : list->cmd_buffer) {
        if (cmd.user_callback) {
          if (cmd.user_callback == draw_callback_reset_render_state) { set_state(data, commands, frame, width, height); }
          else { cmd.user_callback(list, &cmd); }
          bound = VK_NULL_HANDLE;
          continue;
        }
        float x1 = max_of((cmd.clip_rect.x - data->display_pos.x) * data->framebuffer_scale.x, 0.0f);
        float y1 = max_of((cmd.clip_rect.y - data->display_pos.y) * data->framebuffer_scale.y, 0.0f);
        float x2 = min_of((cmd.clip_rect.z - data->display_pos.x) * data->framebuffer_scale.x, width);
        float y2 = min_of((cmd.clip_rect.w - data->display_pos.y) * data->framebuffer_scale.y, height);
        if (data->framebuffer_scale.x != 1.0f || data->framebuffer_scale.y != 1.0f) {
          // edges are rounded, not sizes: on a zoomed page a clip ended a row before the next began, a line through the window
          for (float* edge : {&x1, &y1, &x2, &y2}) { *edge = floor(*edge + 0.5f); }
        }
        if (x2 <= x1 || y2 <= y1) { continue; }
        const VkRect2D clip = {{(int32_t)x1, (int32_t)y1}, {(uint32_t)(x2 - x1), (uint32_t)(y2 - y1)}};
        vkCmdSetScissor(commands, 0, 1, &clip);
        const VkDescriptorSet set = (VkDescriptorSet)cmd.get_tex_id();
        if (set != bound) { vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, v.layout, 0, 1, &set, 0, NULL); }
        bound = set;
        vkCmdDraw(commands, 4, cmd.elem_count, 0, first + cmd.first_shape);
      }
      first += (uint32_t)list->shapes.size;
    }
    const VkRect2D all = {{0, 0}, {(uint32_t)width, (uint32_t)height}};
    vkCmdSetScissor(commands, 0, 1, &all);
  }

  //------------------------------------------------------- the window's pictures

  int vulkan_min_images(VkPresentModeKHR mode) {
    return mode == VK_PRESENT_MODE_MAILBOX_KHR ? 3 : mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? 1 : 2;
  }

  static void free_frames(VkDevice device, vulkan_window_t* w) {
    for (vulkan_window_t::frame_t& frame : w->frames) {
      vkDestroyFramebuffer(device, frame.framebuffer, NULL);
      vkDestroyImageView(device, frame.view, NULL);
    }
    w->frames.clear();
    vkDestroyRenderPass(device, w->render_pass, NULL);
    w->render_pass = VK_NULL_HANDLE;
  }

  void vulkan_make_window(VkPhysicalDevice gpu, VkDevice device, vulkan_window_t* w, int width, int height, uint32_t min_images,
    void (*check_result)(int)) {
    auto check = [=](VkResult result) {
      if (result != VK_SUCCESS && check_result) { check_result(result); }
    };
    check(vkDeviceWaitIdle(device));
    free_frames(device, w);

    VkSurfaceCapabilitiesKHR can;
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, w->surface, &can));
    if (can.currentExtent.width != 0xffffffff) {
      width = (int)can.currentExtent.width;
      height = (int)can.currentExtent.height;
    }
    w->width = width;
    w->height = height;
    const VkSwapchainKHR old = w->swapchain;
    VkSwapchainCreateInfoKHR info = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = w->surface;
    info.minImageCount = max_of(min_images, can.minImageCount);
    if (can.maxImageCount) { info.minImageCount = min_of(info.minImageCount, can.maxImageCount); }
    info.imageFormat = w->surface_format.format;
    info.imageColorSpace = w->surface_format.colorSpace;
    info.imageExtent = {(uint32_t)width, (uint32_t)height};
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.preTransform = (can.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                                                                                          : can.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = w->present_mode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = old;
    w->swapchain = VK_NULL_HANDLE;
    check(vkCreateSwapchainKHR(device, &info, NULL, &w->swapchain));
    vkDestroySwapchainKHR(device, old, NULL);

    VkAttachmentDescription picture = {};
    picture.format = w->surface_format.format;
    picture.samples = VK_SAMPLE_COUNT_1_BIT;
    picture.loadOp = w->clear_enable ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    picture.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    picture.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    picture.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    picture.initialLayout = w->clear_enable ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    picture.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    const VkAttachmentReference color = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription pass = {};
    pass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    pass.colorAttachmentCount = 1;
    pass.pColorAttachments = &color;
    VkSubpassDependency after = {};
    after.srcSubpass = VK_SUBPASS_EXTERNAL;
    after.srcStageMask = after.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    after.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo render = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    render.attachmentCount = render.subpassCount = render.dependencyCount = 1;
    render.pAttachments = &picture;
    render.pSubpasses = &pass;
    render.pDependencies = &after;
    check(vkCreateRenderPass(device, &render, NULL, &w->render_pass));

    w->image_count = 0;
    check(vkGetSwapchainImagesKHR(device, w->swapchain, &w->image_count, NULL));
    vector_t<VkImage> images;
    images.resize((int)w->image_count);
    check(vkGetSwapchainImagesKHR(device, w->swapchain, &w->image_count, images.data));
    for (VkImage image : images) {
      vulkan_window_t::frame_t frame = {image, VK_NULL_HANDLE, VK_NULL_HANDLE};
      VkImageViewCreateInfo view = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      view.image = image;
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = w->surface_format.format;
      view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      check(vkCreateImageView(device, &view, NULL, &frame.view));
      VkFramebufferCreateInfo target = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
      target.renderPass = w->render_pass;
      target.attachmentCount = 1;
      target.pAttachments = &frame.view;
      target.width = (uint32_t)width;
      target.height = (uint32_t)height;
      target.layers = 1;
      check(vkCreateFramebuffer(device, &target, NULL, &frame.framebuffer));
      w->frames.push_back(frame);
    }
  }

  void vulkan_destroy_window(VkInstance instance, VkDevice device, vulkan_window_t* w) {
    vkDeviceWaitIdle(device);
    free_frames(device, w);
    vkDestroySwapchainKHR(device, w->swapchain, NULL);
    vkDestroySurfaceKHR(instance, w->surface, NULL);
    *w = vulkan_window_t();
  }

#endif
}
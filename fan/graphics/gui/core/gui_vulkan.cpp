module;

#if defined(FAN_2D)
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "gui_shaders.h"
#endif

module fan.graphics.gui.vulkan;

#if defined(FAN_2D)

import fan.graphics.gui.core;

//------------------------------------------------------- the state

struct Buffer
{
    VkBuffer       Handle;
    VkDeviceMemory Memory;
    VkDeviceSize   Size;
};
// what the gpu may still read while the next frame is made
struct RingFrame
{
    Buffer          Shapes, Letters;
    VkCommandPool   Pool;
    VkCommandBuffer Upload;
};
static struct VulkanState
{
    GuiVulkanInfo         Info;
    bool                  Ready;
    VkSampler             Sampler;
    VkDescriptorSetLayout SetLayout;
    VkPipelineLayout      Layout;
    VkPipeline            Pipeline, Subpixel;      // Subpixel: each colour blended by its own coverage
    VkImage               Atlas;
    VkDeviceMemory        AtlasMemory;
    VkImageView           AtlasView;
    VkDescriptorSet       AtlasSet;
    int                   AtlasHeight;
    uint32_t              Now;
} v;
static ImVector<RingFrame> ring;
static bool dual_source = false, subpixel_atlas = false;

static void check(VkResult result)
{
    if (result != VK_SUCCESS && v.Info.Check)
        v.Info.Check(result);
}

static uint32_t memory_type(VkMemoryPropertyFlags wanted, uint32_t bits)
{
    VkPhysicalDeviceMemoryProperties has;
    vkGetPhysicalDeviceMemoryProperties(v.Info.PhysicalDevice, &has);
    for (uint32_t i = 0; i < has.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (has.memoryTypes[i].propertyFlags & wanted) == wanted)
            return i;
    return 0;
}
static VkDeviceMemory allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags wanted)
{
    VkMemoryAllocateInfo info = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    info.allocationSize = need.size;
    info.memoryTypeIndex = memory_type(wanted, need.memoryTypeBits);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    check(vkAllocateMemory(v.Info.Device, &info, NULL, &memory));
    return memory;
}

static void free_buffer(Buffer& b)
{
    vkDestroyBuffer(v.Info.Device, b.Handle, NULL);
    vkFreeMemory(v.Info.Device, b.Memory, NULL);
    b = {};
}
// at least that large, open for writing. Close it after
static void* open_buffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage)
{
    if (b.Size < size)
    {
        free_buffer(b);
        VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        info.size = b.Size = ImMax<VkDeviceSize>(size + size / 2, 1024 * 64);
        info.usage = usage;
        check(vkCreateBuffer(v.Info.Device, &info, NULL, &b.Handle));
        VkMemoryRequirements need;
        vkGetBufferMemoryRequirements(v.Info.Device, b.Handle, &need);
        b.Memory = allocate(need, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(v.Info.Device, b.Handle, b.Memory, 0));
    }
    void* to = NULL;
    check(vkMapMemory(v.Info.Device, b.Memory, 0, VK_WHOLE_SIZE, 0, &to));
    return to;
}
static void close_buffer(Buffer& b) { vkUnmapMemory(v.Info.Device, b.Memory); }

//------------------------------------------------------- pictures

static void write_set(VkDescriptorSet set, VkSampler sampler, VkImageView view, VkImageLayout layout)
{
    const VkDescriptorImageInfo image = { sampler, view, layout };
    VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = set;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(v.Info.Device, 1, &write, 0, NULL);
}
VkDescriptorSet GuiVulkanAddTexture(VkSampler sampler, VkImageView view, VkImageLayout layout)
{
    VkDescriptorSetAllocateInfo info = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    info.descriptorPool = v.Info.DescriptorPool;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &v.SetLayout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    check(vkAllocateDescriptorSets(v.Info.Device, &info, &set));
    if (set)
        write_set(set, sampler, view, layout);
    return set;
}
void GuiVulkanRemoveTexture(VkDescriptorSet set)
{
    if (v.Ready && set)
        vkFreeDescriptorSets(v.Info.Device, v.Info.DescriptorPool, 1, &set);
}

static void free_atlas()
{
    vkDestroyImageView(v.Info.Device, v.AtlasView, NULL);
    vkDestroyImage(v.Info.Device, v.Atlas, NULL);
    vkFreeMemory(v.Info.Device, v.AtlasMemory, NULL);
}
static void make_atlas(int height)
{
    if (v.Atlas)
    {
        vkQueueWaitIdle(v.Info.Queue);
        free_atlas();
    }
    VkImageCreateInfo info = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = { (uint32_t)ImFontAtlas::Width, (uint32_t)height, 1 };
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    check(vkCreateImage(v.Info.Device, &info, NULL, &v.Atlas));
    VkMemoryRequirements need;
    vkGetImageMemoryRequirements(v.Info.Device, v.Atlas, &need);
    v.AtlasMemory = allocate(need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkBindImageMemory(v.Info.Device, v.Atlas, v.AtlasMemory, 0));
    VkImageViewCreateInfo view = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = v.Atlas;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = info.format;
    view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    check(vkCreateImageView(v.Info.Device, &view, NULL, &v.AtlasView));
    // the same set: this frame's shapes already say it
    if (v.AtlasSet)
        write_set(v.AtlasSet, v.Sampler, v.AtlasView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    else
        v.AtlasSet = GuiVulkanAddTexture(v.Sampler, v.AtlasView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    v.AtlasHeight = height;
}

// the letters that are new. The picture is made again when it grew
static void upload_letters(RingFrame& frame)
{
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    const bool grown = atlas->Height != v.AtlasHeight;
    if (atlas->Height == 0 || (!grown && atlas->DirtyMaxX <= atlas->DirtyMinX))
        return;
    if (grown)
    {
        make_atlas(atlas->Height);
        atlas->DirtyMinX = atlas->DirtyMinY = 0;
        atlas->DirtyMaxX = ImFontAtlas::Width;
        atlas->DirtyMaxY = atlas->Height;
    }
    const int x = atlas->DirtyMinX, y = atlas->DirtyMinY, width = atlas->DirtyMaxX - x, height = atlas->DirtyMaxY - y;
    ImU32* to = (ImU32*)open_buffer(frame.Letters, (VkDeviceSize)width * height * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    for (int row = 0; row < height; row++)
        memcpy(to + (size_t)row * width, atlas->Pixels + (size_t)(y + row) * ImFontAtlas::Width + x, (size_t)width * 4);
    close_buffer(frame.Letters);

    if (!frame.Pool)
    {
        VkCommandPoolCreateInfo info = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        info.queueFamilyIndex = v.Info.QueueFamily;
        check(vkCreateCommandPool(v.Info.Device, &info, NULL, &frame.Pool));
        VkCommandBufferAllocateInfo one = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        one.commandPool = frame.Pool;
        one.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(v.Info.Device, &one, &frame.Upload));
    }
    check(vkResetCommandPool(v.Info.Device, frame.Pool, 0));
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(frame.Upload, &begin));
    VkImageMemoryBarrier wait = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    wait.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    wait.oldLayout = grown ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    wait.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    wait.srcQueueFamilyIndex = wait.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    wait.image = v.Atlas;
    wait.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdPipelineBarrier(frame.Upload, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &wait);
    VkBufferImageCopy copy = {};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageOffset = { x, y, 0 };
    copy.imageExtent = { (uint32_t)width, (uint32_t)height, 1 };
    vkCmdCopyBufferToImage(frame.Upload, frame.Letters.Handle, v.Atlas, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    wait.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    wait.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    wait.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    wait.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(frame.Upload, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &wait);
    check(vkEndCommandBuffer(frame.Upload));
    VkSubmitInfo submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.Upload;
    check(vkQueueSubmit(v.Info.Queue, 1, &submit, VK_NULL_HANDLE));
    atlas->DirtyMinX = atlas->DirtyMinY = atlas->DirtyMaxX = atlas->DirtyMaxY = 0;
}

//------------------------------------------------------- start and end

static VkShaderModule make_shader(const void* code, size_t size)
{
    VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    info.codeSize = size;
    info.pCode = (const uint32_t*)code;
    VkShaderModule shader = VK_NULL_HANDLE;
    check(vkCreateShaderModule(v.Info.Device, &info, NULL, &shader));
    return shader;
}

static VkPipeline make_pipeline(VkShaderModule vertex, VkShaderModule fragment, bool subpixel)
{
    VkPipelineShaderStageCreateInfo stages[2] = { { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO }, { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO } };
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[0].pName = stages[1].pName = "main";

    const VkVertexInputBindingDescription shape = { 0, sizeof(ImDrawShape), VK_VERTEX_INPUT_RATE_INSTANCE };
    VkVertexInputAttributeDescription parts[4];
    for (uint32_t i = 0; i < 4; i++)
        parts[i] = { i, 0, i < 3 ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R32G32B32A32_UINT, i * 16 };
    VkPipelineVertexInputStateCreateInfo input = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    input.vertexBindingDescriptionCount = 1;
    input.pVertexBindingDescriptions = &shape;
    input.vertexAttributeDescriptionCount = 4;
    input.pVertexAttributeDescriptions = parts;
    VkPipelineInputAssemblyStateCreateInfo corners = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    corners.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo samples = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    samples.rasterizationSamples = v.Info.Samples ? v.Info.Samples : VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };

    VkPipelineColorBlendAttachmentState blend = {};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = subpixel ? VK_BLEND_FACTOR_SRC1_COLOR : VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstColorBlendFactor = subpixel ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blends = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    blends.attachmentCount = 1;
    blends.pAttachments = &blend;
    const VkDynamicState changing[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = changing;

    VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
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
    info.layout = v.Layout;
    info.renderPass = v.Info.RenderPass;
    VkPipeline pipeline = VK_NULL_HANDLE;
    check(vkCreateGraphicsPipelines(v.Info.Device, VK_NULL_HANDLE, 1, &info, NULL, &pipeline));
    return pipeline;
}

void GuiVulkanSetDualSource(bool supported) { dual_source = supported; }
void GuiVulkanSetSubpixelAtlas(bool enabled) { subpixel_atlas = enabled; ImGui::SetTextSubpixel(enabled); }
bool GuiVulkanHasSubpixelText() { return v.Ready ? v.Subpixel != VK_NULL_HANDLE : dual_source; }
bool GuiVulkanReady() { return v.Ready; }

void GuiVulkanInit(const GuiVulkanInfo& info)
{
    v = {};
    v.Info = info;
    v.Ready = true;

    VkSamplerCreateInfo sampler = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    check(vkCreateSampler(info.Device, &sampler, NULL, &v.Sampler));

    const VkDescriptorSetLayoutBinding picture = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo set = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set.bindingCount = 1;
    set.pBindings = &picture;
    check(vkCreateDescriptorSetLayout(info.Device, &set, NULL, &v.SetLayout));

    const VkPushConstantRange place = { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 4 };
    VkPipelineLayoutCreateInfo layout = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &v.SetLayout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &place;
    check(vkCreatePipelineLayout(info.Device, &layout, NULL, &v.Layout));

    const VkShaderModule vertex = make_shader(gui_vertex_spv, sizeof(gui_vertex_spv));
    const VkShaderModule fragment = make_shader(gui_fragment_spv, sizeof(gui_fragment_spv));
    v.Pipeline = make_pipeline(vertex, fragment, false);
    if (dual_source)
    {
        const VkShaderModule subpixel = make_shader(gui_fragment_subpixel_spv, sizeof(gui_fragment_subpixel_spv));
        v.Subpixel = make_pipeline(vertex, subpixel, true);
        vkDestroyShaderModule(info.Device, subpixel, NULL);
    }
    vkDestroyShaderModule(info.Device, fragment, NULL);
    vkDestroyShaderModule(info.Device, vertex, NULL);

    ring.resize((int)info.ImageCount);
    memset((void*)ring.Data, 0, ring.size_in_bytes());
}

void GuiVulkanShutdown()
{
    if (!v.Ready)
        return;
    const VkDevice device = v.Info.Device;
    vkDeviceWaitIdle(device);
    for (RingFrame& frame : ring)
    {
        free_buffer(frame.Shapes);
        free_buffer(frame.Letters);
        vkDestroyCommandPool(device, frame.Pool, NULL);
    }
    ring.clear();
    GuiVulkanRemoveTexture(v.AtlasSet);
    ImGui::GetIO().Fonts->SetTexID(0);
    free_atlas();
    vkDestroySampler(device, v.Sampler, NULL);
    vkDestroyPipeline(device, v.Pipeline, NULL);
    vkDestroyPipeline(device, v.Subpixel, NULL);
    vkDestroyPipelineLayout(device, v.Layout, NULL);
    vkDestroyDescriptorSetLayout(device, v.SetLayout, NULL);
    v = {};
}

void GuiVulkanNewFrame()
{
    // what the shapes name before the first letter was drawn: an empty picture
    if (!v.AtlasSet)
    {
        make_atlas(1);
        ImGui::GetIO().Fonts->SetTexID((ImTextureID)v.AtlasSet);
    }
}

//------------------------------------------------------- a frame

static void set_state(ImDrawData* data, VkCommandBuffer commands, const RingFrame& frame, float width, float height)
{
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, subpixel_atlas && v.Subpixel ? v.Subpixel : v.Pipeline);
    if (data->TotalShapes > 0)
    {
        const VkDeviceSize from = 0;
        vkCmdBindVertexBuffers(commands, 0, 1, &frame.Shapes.Handle, &from);
    }
    const VkViewport viewport = { 0.0f, 0.0f, width, height, 0.0f, 1.0f };
    vkCmdSetViewport(commands, 0, 1, &viewport);
    const float x = 2.0f / data->DisplaySize.x, y = 2.0f / data->DisplaySize.y;
    const float place[4] = { x, y, -1.0f - data->DisplayPos.x * x, -1.0f - data->DisplayPos.y * y };
    vkCmdPushConstants(commands, v.Layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(place), place);
}

void GuiVulkanRender(ImDrawData* data, VkCommandBuffer commands)
{
    const float width = ImTrunc(data->DisplaySize.x * data->FramebufferScale.x), height = ImTrunc(data->DisplaySize.y * data->FramebufferScale.y);
    if (width <= 0 || height <= 0)
        return;
    v.Now = (v.Now + 1) % (uint32_t)ring.Size;
    RingFrame& frame = ring[(int)v.Now];
    upload_letters(frame);

    if (data->TotalShapes > 0)
    {
        ImDrawShape* to = (ImDrawShape*)open_buffer(frame.Shapes, (VkDeviceSize)data->TotalShapes * sizeof(ImDrawShape), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        for (const ImDrawList* list : data->CmdLists)
        {
            if (list->Shapes.Size > 0)
                memcpy((void*)to, list->Shapes.Data, list->Shapes.size_in_bytes());
            to += list->Shapes.Size;
        }
        close_buffer(frame.Shapes);
    }
    set_state(data, commands, frame, width, height);

    uint32_t first = 0;
    VkDescriptorSet bound = VK_NULL_HANDLE;
    for (const ImDrawList* list : data->CmdLists)
    {
        for (const ImDrawCmd& cmd : list->CmdBuffer)
        {
            if (cmd.UserCallback)
            {
                if (cmd.UserCallback == ImDrawCallback_ResetRenderState)
                    set_state(data, commands, frame, width, height);
                else
                    cmd.UserCallback(list, &cmd);
                bound = VK_NULL_HANDLE;
                continue;
            }
            const float x1 = ImMax((cmd.ClipRect.x - data->DisplayPos.x) * data->FramebufferScale.x, 0.0f);
            const float y1 = ImMax((cmd.ClipRect.y - data->DisplayPos.y) * data->FramebufferScale.y, 0.0f);
            const float x2 = ImMin((cmd.ClipRect.z - data->DisplayPos.x) * data->FramebufferScale.x, width);
            const float y2 = ImMin((cmd.ClipRect.w - data->DisplayPos.y) * data->FramebufferScale.y, height);
            if (x2 <= x1 || y2 <= y1)
                continue;
            const VkRect2D clip = { { (int32_t)x1, (int32_t)y1 }, { (uint32_t)(x2 - x1), (uint32_t)(y2 - y1) } };
            vkCmdSetScissor(commands, 0, 1, &clip);
            const VkDescriptorSet set = (VkDescriptorSet)cmd.GetTexID();
            if (set != bound)
                vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, v.Layout, 0, 1, &set, 0, NULL);
            bound = set;
            vkCmdDraw(commands, 4, cmd.ElemCount, 0, first + cmd.FirstShape);
        }
        first += (uint32_t)list->Shapes.Size;
    }
    const VkRect2D all = { { 0, 0 }, { (uint32_t)width, (uint32_t)height } };
    vkCmdSetScissor(commands, 0, 1, &all);
}

//------------------------------------------------------- the window's pictures

int GuiVulkanMinImages(VkPresentModeKHR mode)
{
    return mode == VK_PRESENT_MODE_MAILBOX_KHR ? 3 : mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? 1 : 2;
}

static void free_frames(VkDevice device, GuiVulkanWindow* w)
{
    for (GuiVulkanWindow::Frame& frame : w->Frames)
    {
        vkDestroyFramebuffer(device, frame.Framebuffer, NULL);
        vkDestroyImageView(device, frame.View, NULL);
    }
    w->Frames.clear();
    vkDestroyRenderPass(device, w->RenderPass, NULL);
    w->RenderPass = VK_NULL_HANDLE;
}

void GuiVulkanMakeWindow(VkPhysicalDevice gpu, VkDevice device, GuiVulkanWindow* w, int width, int height, uint32_t min_images, void (*check_result)(int))
{
    auto check = [=](VkResult result) { if (result != VK_SUCCESS && check_result) check_result(result); };
    check(vkDeviceWaitIdle(device));
    free_frames(device, w);

    VkSurfaceCapabilitiesKHR can;
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, w->Surface, &can));
    if (can.currentExtent.width != 0xffffffff)
    {
        width = (int)can.currentExtent.width;
        height = (int)can.currentExtent.height;
    }
    w->Width = width;
    w->Height = height;
    const VkSwapchainKHR old = w->Swapchain;
    VkSwapchainCreateInfoKHR info = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
    info.surface = w->Surface;
    info.minImageCount = ImMax(min_images, can.minImageCount);
    if (can.maxImageCount)
        info.minImageCount = ImMin(info.minImageCount, can.maxImageCount);
    info.imageFormat = w->SurfaceFormat.format;
    info.imageColorSpace = w->SurfaceFormat.colorSpace;
    info.imageExtent = { (uint32_t)width, (uint32_t)height };
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.preTransform = (can.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : can.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = w->PresentMode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = old;
    w->Swapchain = VK_NULL_HANDLE;
    check(vkCreateSwapchainKHR(device, &info, NULL, &w->Swapchain));
    vkDestroySwapchainKHR(device, old, NULL);

    VkAttachmentDescription picture = {};
    picture.format = w->SurfaceFormat.format;
    picture.samples = VK_SAMPLE_COUNT_1_BIT;
    picture.loadOp = w->ClearEnable ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    picture.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    picture.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    picture.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    picture.initialLayout = w->ClearEnable ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    picture.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    const VkAttachmentReference color = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription pass = {};
    pass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    pass.colorAttachmentCount = 1;
    pass.pColorAttachments = &color;
    VkSubpassDependency after = {};
    after.srcSubpass = VK_SUBPASS_EXTERNAL;
    after.srcStageMask = after.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    after.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo render = { VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    render.attachmentCount = render.subpassCount = render.dependencyCount = 1;
    render.pAttachments = &picture;
    render.pSubpasses = &pass;
    render.pDependencies = &after;
    check(vkCreateRenderPass(device, &render, NULL, &w->RenderPass));

    w->ImageCount = 0;
    check(vkGetSwapchainImagesKHR(device, w->Swapchain, &w->ImageCount, NULL));
    ImVector<VkImage> images;
    images.resize((int)w->ImageCount);
    check(vkGetSwapchainImagesKHR(device, w->Swapchain, &w->ImageCount, images.Data));
    for (VkImage image : images)
    {
        GuiVulkanWindow::Frame frame = { image, VK_NULL_HANDLE, VK_NULL_HANDLE };
        VkImageViewCreateInfo view = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = w->SurfaceFormat.format;
        view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        check(vkCreateImageView(device, &view, NULL, &frame.View));
        VkFramebufferCreateInfo target = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        target.renderPass = w->RenderPass;
        target.attachmentCount = 1;
        target.pAttachments = &frame.View;
        target.width = (uint32_t)width;
        target.height = (uint32_t)height;
        target.layers = 1;
        check(vkCreateFramebuffer(device, &target, NULL, &frame.Framebuffer));
        w->Frames.push_back(frame);
    }
}

void GuiVulkanDestroyWindow(VkInstance instance, VkDevice device, GuiVulkanWindow* w)
{
    vkDeviceWaitIdle(device);
    free_frames(device, w);
    vkDestroySwapchainKHR(device, w->Swapchain, NULL);
    vkDestroySurfaceKHR(instance, w->Surface, NULL);
    *w = GuiVulkanWindow();
}

#endif

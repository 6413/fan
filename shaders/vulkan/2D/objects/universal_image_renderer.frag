#version 450

layout(location = 0) in vec2 texture_coordinate;
layout(location = 0) out vec4 o_attachment0;

layout(push_constant) uniform constants_t {
  uint texture_id;
  uint camera_id;
  uint texture_id1;
  uint texture_id2;
  uint texture_id3;
  uint pad0;
  uint pad1;
  float ambient_floor;
  vec4 lighting_ambient;
} constants;

layout(set = 0, binding = 2) uniform sampler2D textures[1024];

void main() {
  // as it is, without the scene's light, like the pictures in planes (nv12.frag)
  o_attachment0 = texture(textures[constants.texture_id], texture_coordinate);
}
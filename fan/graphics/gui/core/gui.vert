#version 450 core
// One gui shape, four corners as a strip. Kinds and fields: draw_list.h
layout(location = 0) in vec4 a;
layout(location = 1) in vec4 b;
layout(location = 2) in vec4 u;
layout(location = 3) in uvec4 c;
layout(push_constant) uniform constants_t { vec2 scale; vec2 move; } pc;

layout(location = 0) out vec4 color;
layout(location = 1) out vec2 uv;
layout(location = 2) out vec2 local;
layout(location = 3) flat out vec4 data;
layout(location = 4) flat out uint kind;

void main() {
  bool right = (gl_VertexIndex & 1) != 0, low = (gl_VertexIndex & 2) != 0;
  vec2 pos;
  color = unpackUnorm4x8(c.x);
  uv = vec2(0);
  local = vec2(0);
  data = vec4(0);
  kind = c.w;
  switch (c.w & 15u) {
    case 1u: case 5u: case 6u: {                 // rounded box, rounded picture, soft spot
      vec2 half_size = (a.zw - a.xy) * 0.5;
      float grow = (c.w & 15u) >= 5u ? 0.0 : 1.0 + b.y * 0.5;
      local = vec2(right ? 1.0 : -1.0, low ? 1.0 : -1.0) * (half_size + grow);
      pos = (a.xy + a.zw) * 0.5 + local;
      uv = vec2(right ? u.z : u.x, low ? u.w : u.y);
      data = vec4(half_size, b.xy);
      break;
    }
    case 2u:                                     // a piece of a line
      pos = low ? (right ? b.zw : b.xy) : (right ? a.zw : a.xy);
      if (low) color = unpackUnorm4x8(c.y);
      local.x = right ? u.x : -u.x;
      data.x = u.y;
      break;
    case 3u:                                     // triangle
      pos = gl_VertexIndex == 0 ? a.xy : gl_VertexIndex == 1 ? a.zw : b.xy;
      uv = gl_VertexIndex == 0 ? b.zw : gl_VertexIndex == 1 ? u.xy : u.zw;
      color = unpackUnorm4x8(gl_VertexIndex == 0 ? c.x : gl_VertexIndex == 1 ? c.y : c.z);
      break;
    case 4u:                                     // picture or letter
      pos = low ? (right ? b.zw : b.xy) : (right ? a.zw : a.xy);
      uv = vec2(right ? u.z : u.x, low ? u.w : u.y);
      break;
    default:                                     // plain box
      pos = vec2(right ? a.z : a.x, low ? a.w : a.y);
  }
  gl_Position = vec4(pos * pc.scale + pc.move, 0, 1);
}

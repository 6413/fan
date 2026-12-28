#version 450 core
#ifdef SUBPIXEL
// each colour is blended by its own coverage, the second output
layout(location = 0, index = 0) out vec4 result;
layout(location = 0, index = 1) out vec4 blend;
#else
layout(location = 0) out vec4 result;
#endif
layout(set = 0, binding = 0) uniform sampler2D picture;
layout(location = 0) in vec4 color;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec2 local;
layout(location = 3) flat in vec4 data;
layout(location = 4) flat in uint kind;

// The blend runs on the screen's gamma-encoded values, where half coverage looks much less than half: light text on dark
// came out thin and grey, dark text on light too heavy. Coverage is corrected as a linear blend would give it against the
// opposite background, with gamma 1.8 like Windows' ClearType default
vec3 correct(vec3 a) {
  const float g = 1.0 / 1.8;
  float light = clamp(dot(color.rgb, vec3(0.30, 0.59, 0.11)), 0.0, 1.0);
  return mix(1.0 - pow(1.0 - a, vec3(g)), pow(a, vec3(g)), light);
}

float box_edge() {
  uint corner = (local.x > 0.0 ? 1u : 0u) + (local.y > 0.0 ? 2u : 0u);
  float radius = (kind >> (8u + corner) & 1u) != 0u ? data.z : 0.0;
  vec2 q = abs(local) - data.xy + radius;
  return radius == 0.0 ? max(q.x, q.y) : length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

void main() {
  bool letter = (kind & 32u) != 0u;
  vec4 t = texture(picture, letter ? uv / vec2(textureSize(picture, 0)) : uv);   // a letter's place is in pixels
  vec4 c = color;
  uint shape = kind & 15u;
  if (shape == 1u) {
    float d = box_edge();
    c.a *= clamp(0.5 - (data.w > 0.0 ? abs(d) - data.w * 0.5 : d), 0.0, 1.0);
  }
  else if (shape == 2u) c.a *= clamp(data.x + 0.5 - abs(local.x), 0.0, 1.0);
  else if (shape == 6u) c.a *= 1.0 - smoothstep(0.33, 1.0, length(local / data.xy));
  else if (shape == 5u) c.a *= clamp(0.5 - box_edge(), 0.0, 1.0);
#ifdef SUBPIXEL
  // a subpixel letter's texel is red, green and blue coverage with alpha 0; grey letters and emoji have alpha
  if ((kind & 160u) == 32u && t.a <= 0.5 / 255.0) {
    vec3 cover = clamp(t.rgb, 0.0, 1.0);
    if ((kind & 64u) != 0u) cover = vec3((cover.r + cover.g + cover.b) / 3.0);
    cover = correct(cover) * c.a;
    float most = max(cover.r, max(cover.g, cover.b));
    result = vec4(c.rgb, most);
    blend = vec4(cover, most);
    return;
  }
#endif
  if ((kind & 160u) == 32u) c.a *= t.a;
  else if ((kind & 16u) != 0u) c *= t;
  result = c;
#ifdef SUBPIXEL
  blend = vec4(c.a);
#endif
}

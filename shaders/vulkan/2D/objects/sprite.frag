#version 450

layout(location = 0) in vec4 instance_color;
layout(location = 1) in vec2 texture_coordinate;
layout(location = 2) in flat uvec4 instance_texture_ids;
layout(location = 3) in flat uint fs_flags;
layout(location = 4) in flat float object_seed;
layout(location = 0) out vec4 o_attachment0;

layout(push_constant) uniform constants_t {
  uint _pad0;
  uint camera_id;
  uint default_texture_id;
  uint _pad2;
  uint _pad3;
  float time;
  uint lightmap_id;
  float ambient_floor;
  vec4 lighting_ambient;
} constants;

layout(set = 0, binding = 2) uniform sampler2D textures[1024];
// lighting for sprites with sprite_flags_e::material, set by fan::graphics::set_material_lighting
// (screen pixels: x right, y down, z toward the viewer)
layout(set = 0, binding = 3) uniform u_t {
  vec4 u_ambient;          // rgb ambient light
  vec4 u_key;              // xyz direction toward the key light, w unused
  vec4 u_key_color;        // rgb key light color * intensity
  vec4 u_rim;              // xyz direction toward the rim light (set_material_rim_light)
  vec4 u_rim_color;        // rgb, 0 when off
  vec4 u_lights[8];        // xy screen position, z height, w radius, in pixels
  vec4 u_light_colors[8];  // rgb color * intensity
  int u_light_count;
} u;

// normal map in images[1] (xyz = normal * 0.5 + 0.5 in the texture's frame, y down the image),
// material map in images[2]: r specular strength, g gloss, b ambient occlusion, a metalness
// physically based (as in Unreal): GGX highlights, Smith visibility, Schlick fresnel; reflectance at head-on 0.08 * r
// for non-metals (r = 0.5 gives the usual 4%), the color itself for metals; roughness = 1 - gloss
const float PI = 3.14159265;
vec3 pbr_light(vec3 n, vec3 v, vec3 l, vec3 base, vec3 f0, float rough, float metal) {
  float nl = max(dot(n, l), 0.0);
  if (nl <= 0.0) return vec3(0.0);
  vec3 h = normalize(l + v);
  float nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.0), vh = max(dot(v, h), 0.0);
  float a = max(rough * rough, 0.002), a2 = a * a;
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * d * d);
  float k = a * 0.5;
  float V = 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
  vec3 F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  vec3 kd = (1.0 - F) * (1.0 - metal);
  return (kd * base + D * V * F * PI) * nl; // light colors are what a white matte surface facing the light shows
}

vec4 material_shade(vec4 albedo) {
  vec3 nt = texture(textures[instance_texture_ids.y], texture_coordinate).xyz * 2.0 - 1.0;
  vec4 mat = texture(textures[instance_texture_ids.z], texture_coordinate);
  // the texture's axes on screen from how its coordinates change across pixels, so turned sprites light right
  vec2 dx = dFdx(texture_coordinate), dy = dFdy(texture_coordinate);
  float det = dx.x * dy.y - dy.x * dx.y;
  vec2 tu = vec2(1.0, 0.0), tv = vec2(0.0, 1.0);
  if (abs(det) > 1e-12) {
    tu = normalize(vec2(dy.y, -dx.y) / det);
    tv = normalize(vec2(-dy.x, dx.x) / det);
  }
  vec3 n = normalize(vec3(tu * nt.x + tv * nt.y, nt.z));
  // a camera above the middle of the screen, as high as 1.2 screen widths
  vec2 vp = vec2(textureSize(textures[constants.lightmap_id], 0));
  vec3 v = normalize(vec3(vp * 0.5 - gl_FragCoord.xy, vp.x * 1.2));
  float metal = mat.a, rough = clamp(1.0 - mat.g, 0.04, 1.0), ao = mat.b;
  vec3 base = albedo.rgb;
  vec3 f0 = mix(vec3(0.08 * mat.r), base, metal);
  vec3 c = vec3(0.0);
  c += u.u_key_color.rgb * pbr_light(n, v, normalize(u.u_key.xyz), base, f0, rough, metal) * mix(0.6, 1.0, ao);
  if (dot(u.u_rim_color.rgb, vec3(1.0)) > 0.0) {
    c += u.u_rim_color.rgb * pbr_light(n, v, normalize(u.u_rim.xyz), base, f0, rough, metal) * ao;
  }
  for (int i = 0; i < min(u.u_light_count, 8); ++i) {
    vec3 d = vec3(u.u_lights[i].xy - gl_FragCoord.xy, u.u_lights[i].z);
    float dist = length(d);
    // inverse square with a smooth window to 0 at the radius (Unreal's point light falloff), full color right under it
    float win = clamp(1.0 - pow(dist / u.u_lights[i].w, 4.0), 0.0, 1.0);
    float fall = win * win * (u.u_lights[i].z * u.u_lights[i].z) / (dist * dist + 1.0);
    c += u.u_light_colors[i].rgb * fall * pbr_light(n, v, d / dist, base, f0, rough, metal);
  }
  // ambient: soft light from the room, and its reflection, blurrier the rougher the surface. How much of the room
  // a surface reflects: Unreal's analytic fit of the environment BRDF (Karis, "Physically Based Shading on Mobile")
  float nv = max(dot(n, v), 1e-3);
  vec4 kr = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(kr.x * kr.x, exp2(-9.28 * nv)) * kr.x + kr.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + kr.zw;
  vec3 F = f0 * ab.x + ab.y;
  vec3 r = reflect(-v, n);
  float sky = r.y * -0.5 + 0.5;
  vec3 room = mix(vec3(0.15), vec3(1.0, 0.97, 0.92), smoothstep(0.1, 0.9, sky));
  room += vec3(1.4, 1.3, 1.15) * smoothstep(0.3, 0.0, abs(r.x + r.y * 0.4 + 0.25)) * smoothstep(0.2, 0.6, sky) * (1.0 - rough);
  room = mix(vec3(0.55), room, (1.0 - rough) * (1.0 - rough));
  vec3 amb = u.u_ambient.rgb;
  c += amb * ao * ((1.0 - F) * (1.0 - metal) * base + F * room * 2.0 * ao);
  // the engine's ambient (lighting.ambient, 1 by default) is the overall light level of these sprites: black is black
  c *= constants.lighting_ambient.rgb;
  // filmic curve (Narkowicz ACES fit), then a light grade: shadows a touch cool, highlights a touch warm (black stays black)
  c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c *= mix(vec3(0.94, 0.98, 1.05), vec3(1.04, 1.0, 0.95), smoothstep(0.05, 0.6, luma));
  return vec4(c, albedo.a);
}

vec3 rgb_to_hsl(vec3 rgb) {
  float maxc = max(max(rgb.r, rgb.g), rgb.b);
  float minc = min(min(rgb.r, rgb.g), rgb.b);
  float delta = maxc - minc;
  float l = (maxc + minc) * 0.5;
  if (delta < 0.00001) {
    return vec3(0.0, 0.0, l);
  }
  float s = delta / (1.0 - abs(2.0 * l - 1.0));
  float h;
  if (maxc == rgb.r) {
    h = (rgb.g - rgb.b) / delta;
    if (h < 0.0) {
      h += 6.0;
    }
  }
  else if (maxc == rgb.g) {
    h = ((rgb.b - rgb.r) / delta) + 2.0;
  }
  else {
    h = ((rgb.r - rgb.g) / delta) + 4.0;
  }
  return vec3(h / 6.0, s, l);
}

vec3 hsl_to_rgb(vec3 hsl) {
  float h = hsl.x;
  float s = hsl.y;
  float l = hsl.z;

  if (s < 0.00001) {
    return vec3(l);
  }

  float q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
  float p = 2.0 * l - q;

  vec3 t = fract(vec3(h + 1.0 / 3.0, h, h - 1.0 / 3.0));

  vec3 rgb;

  for (int i = 0; i < 3; i++) {
    if (t[i] < 1.0 / 6.0) {
      rgb[i] = p + (q - p) * 6.0 * t[i];
    }
    else if (t[i] < 0.5) {
      rgb[i] = q;
    }
    else if (t[i] < 2.0 / 3.0) {
      rgb[i] = p + (q - p) * (2.0 / 3.0 - t[i]) * 6.0;
    }
    else {
      rgb[i] = p;
    }
  }

  return rgb;
}

void main() {

  vec4 tex_color_raw = texture(textures[instance_texture_ids.x], texture_coordinate);
  if ((fs_flags & 32u) != 0u) { // sprite_flags_e::material
    o_attachment0 = material_shade(tex_color_raw * instance_color);
    return;
  }
  vec4 tex_color;

  bool use_hsl = bool(fs_flags & 16u);

  if (use_hsl) {
    vec3 hsl = rgb_to_hsl(tex_color_raw.rgb);

    hsl.x = fract(hsl.x + instance_color.r / 360.0);

    hsl.y = instance_color.g < 0.0
      ? hsl.y * (1.0 + instance_color.g / 100.0)
      : hsl.y + (1.0 - hsl.y) * (instance_color.g / 100.0);

    hsl.z = instance_color.b < 0.0
      ? hsl.z * (1.0 + instance_color.b / 100.0)
      : hsl.z + (1.0 - hsl.z) * (instance_color.b / 100.0);

    hsl.y = clamp(hsl.y, 0.0, 1.0);
    hsl.z = clamp(hsl.z, 0.0, 1.0);

    tex_color_raw.rgb = hsl_to_rgb(hsl);
    tex_color = vec4(tex_color_raw.rgb, tex_color_raw.a * instance_color.a);
  }
  else {
    tex_color = tex_color_raw * instance_color;
  }

  vec2 viewport_size = vec2(textureSize(textures[constants.lightmap_id], 0));
  vec2 lightmap_uv = gl_FragCoord.xy / viewport_size;

  vec3 light = texture(textures[constants.lightmap_id], lightmap_uv).rgb;

  light = pow(light, vec3(2.0));

  vec3 ambient = tex_color_raw.rgb * constants.lighting_ambient.rgb;

  vec3 color = tex_color_raw.rgb * light;

  color += ambient;

  color = color / (1.0 + color);

  if (!use_hsl) {
    color *= instance_color.rgb;
  }

  o_attachment0 = vec4(color, tex_color.a);
}
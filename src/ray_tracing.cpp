// NativeXRenderer - see ray_tracing.h.

#include "ray_tracing.h"

#include "glsl.h"
#include "settings.h"

#include <rex/logging/log_category.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <string>
#include <utility>

namespace native_x_renderer {

using namespace Diligent;

struct RayTracing::ReflectConstants {
  float ray[4], depth_unpack[4];  // as TraceConstants'
  float world[3][4];              // View::world
  uint32_t size[2], step, debug;
  float strength;
  uint32_t views, triangles, history;  // history: the last view's bounced light can be used (D-next-19)
  float last_world[3][4], last_ray[4];
  float bounce, shadows;
  uint32_t sparse;  // 1: every second pixel sends a reflection ray (D-next-30), 2: one in four (D-next-36)
  // The bounced light and the shadows have a place every so many of the view's pixels on both axes, 2 or 4, in this
  // view and in the last (D-next-36).
  uint32_t scale, last_scale, pad[3];
};

namespace {

// The triangles of the first structure; it grows by doubling up to the limit.
constexpr uint32_t kFirstCapacity = 256 * 1024;
constexpr uint32_t kMaxTriangles = 4 * 1024 * 1024;
constexpr uint32_t kCornerCells = 1 << 17;  // as kReflectNormals' kCorners
constexpr uint32_t kSeenCells = 1 << 20;  // as kReflectCommon's kCells
constexpr const char* kGeometry = "scene";
// What is farther from the camera is not in the scene: kIncoming's kReach and 20 units (meters) more, so that a floor
// up to there still mirrors all it did.
constexpr float kSceneReach = 80.0f;
struct NearConstants {
  uint32_t triangles;
  float reach;
  uint32_t pad[2];
};

struct ExpandConstants {
  uint32_t index_offset, triangle_count, first_vertex, flags;
};
constexpr uint32_t kIndexed = 1, kIndex16 = 2, kStrip = 4, kRestart = 8, kShiny = 16, kCube = 32;

// As the block MakePositionComputeShader declares.
struct DrawConstants {
  uint32_t first, last, pad[2];
  float clip_scale[4];  // view = clip * clip_scale + clip.wwww * w_scale
  float w_scale[4];
};

struct TraceConstants {
  float ray[4];           // tangents of the half fields of view, near plane, far plane
  float depth_unpack[4];  // as the ambient occlusion's
  uint32_t size[2], mode, pad;
};

struct GlossConstants {
  float color[4], depth_unpack[4];
};

// A draw's triangles as a plain list of the values the vertex shader takes as gl_VertexIndex. A strip's triangle across
// a restart has its first index three times: no area.
constexpr char kExpand[] = R"(#version 450
layout(local_size_x = 64) in;
layout(std140, binding = 0) uniform RtExpand { uint index_offset, triangle_count, first_vertex, flags; };
layout(std430, binding = 1) readonly buffer RtSource { uint source[]; };
layout(std430, binding = 2) writeonly buffer RtIndices { uint indices[]; };
layout(std430, binding = 3) writeonly buffer RtMarks { uint marks[]; };
uint Index(uint i) {
  if ((flags & 1u) == 0u) return i;
  if ((flags & 2u) == 0u) return source[(index_offset >> 2) + i];
  uint at = (index_offset >> 1) + i;
  return (source[at >> 1] >> ((at & 1u) * 16u)) & 0xFFFFu;
}
void main() {
  uint t = gl_GlobalInvocationID.x;
  if (t >= triangle_count) return;
  uvec3 at = (flags & 4u) != 0u ? uvec3(t, t + 1u + (t & 1u), t + 2u - (t & 1u)) : uvec3(0u, 1u, 2u) + t * 3u;
  uvec3 v = uvec3(Index(at.x), Index(at.y), Index(at.z));
  uint reset = (flags & 2u) != 0u ? 0xFFFFu : 0xFFFFFFFFu;
  if ((flags & 8u) != 0u && any(equal(v, uvec3(reset)))) v = uvec3(0u);
  uint first = first_vertex + t * 3u;
  indices[first] = v.x;
  indices[first + 1u] = v.y;
  indices[first + 2u] = v.z;
  uint mark = (flags >> 4) & 3u;
  marks[first] = mark;
  marks[first + 1u] = mark;
  marks[first + 2u] = mark;
}
)";

// A ray through every pixel against the game's depth. The counters: 0 pixels with a surface in the game's depth, 1 of
// them hit at its depth (within 2 % or 2 cm), 2 hit nearer, 3 hit farther, 4 missed; 5 background pixels, 6 of them
// hit.
// D-next-22. The triangles that are whole farther than what a ray needs are left out of the structure (a corner that is
// not a number): built fast, it sorts the triangles by their place in the box around them all, and a sky or a skyline
// hundreds of meters away puts a whole stage into a few places of it.
constexpr char kNear[] = R"(#version 450
layout(local_size_x = 64) in;
layout(std140, binding = 0) uniform RtNear { uint triangles; float reach; };
layout(std430, binding = 1) buffer RtPositions { vec4 positions[]; };
void main() {
  uint t = gl_GlobalInvocationID.x;
  if (t >= triangles) return;
  uint first = t * 3u;
  vec3 a = positions[first].xyz, b = positions[first + 1u].xyz, c = positions[first + 2u].xyz;
  vec3 nearest = clamp(vec3(0.0), min(a, min(b, c)), max(a, max(b, c)));
  if (dot(nearest, nearest) <= reach * reach) return;
  for (uint i = 0u; i < 3u; ++i) positions[first + i].x = uintBitsToFloat(0x7FC00000u);
}
)";

constexpr char kTrace[] = R"(#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(std140, binding = 0) uniform RtTrace { vec4 ray; vec4 depth_unpack; uvec2 size; uint mode; uint pad; };
layout(binding = 1) uniform accelerationStructureEXT rt_scene;
layout(binding = 2) uniform sampler2D scene_depth;
layout(rgba8, binding = 3) uniform writeonly image2D out_result;
layout(std430, binding = 4) readonly buffer RtPositions { vec4 positions[]; };
layout(std430, binding = 5) buffer RtCounters { uint counters[8]; };
void main() {
  uvec2 pixel = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(pixel, size))) return;
  vec2 ndc = (vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
  float d = (texelFetch(scene_depth, ivec2(pixel), 0).x - depth_unpack.z) * depth_unpack.w;
  float game = depth_unpack.x / (depth_unpack.y - d);
  bool background = !(game > 0.0 && game < ray.w * 0.999);
  // z = 1: the distance along the ray is the view's depth.
  vec3 direction = vec3(ndc * ray.xy, 1.0);
  rayQueryEXT query;
  rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, vec3(0.0), ray.z, direction, ray.w);
  while (rayQueryProceedEXT(query)) {}
  bool hit = rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT;
  float t = hit ? rayQueryGetIntersectionTEXT(query, true) : 0.0;
  float tolerance = max(game * 0.02, 0.02);
  uint kind = background ? (hit ? 6u : 5u) : !hit ? 4u : abs(t - game) <= tolerance ? 1u : t < game ? 2u : 3u;
  atomicAdd(counters[kind], 1u);
  if (kind == 6u) atomicAdd(counters[5], 1u);
  if (!background) atomicAdd(counters[0], 1u);
  vec3 normal = vec3(0.0);
  if (hit) {
    uint first = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true)) * 3u;
    vec3 a = positions[first].xyz, b = positions[first + 1u].xyz, c = positions[first + 2u].xyz;
    normal = normalize(cross(b - a, c - a));
    if (dot(normal, direction) > 0.0) normal = -normal;
  }
  vec3 color = vec3(0.0);
  if (mode == 1u) {
    color = hit ? vec3(exp2(-t * 0.1)) : vec3(0.0, 0.0, 0.2);
  } else if (mode == 2u) {
    color = hit ? normal * vec3(0.5, 0.5, -0.5) + 0.5 : vec3(0.0);
  } else {
    float light = hit ? 0.35 + 0.65 * abs(normal.z) : 1.0;
    // Green: the same surface. Red: the ray stops nearer. Blue: farther. Magenta: missed.
    // Yellow: the game drew nothing.
    vec3 colors[7] = vec3[7](vec3(0.0), vec3(0.2, 0.8, 0.3), vec3(1.0, 0.1, 0.1), vec3(0.1, 0.3, 1.0),
                             vec3(1.0, 0.0, 1.0), vec3(0.0), vec3(0.8, 0.8, 0.1));
    color = colors[kind] * light;
  }
  imageStore(out_result, ivec2(pixel), vec4(color, 1.0));
}
)";

// D-next-17. The shaders' constants, and what the views have shown: the game changes its camera every few seconds, so
// the color of a place out of the view was often in one before. Cells of the world in a hash table, of two sizes.
constexpr char kReflectCommon[] = R"(
layout(std140, binding = 0) uniform RtReflect {
  vec4 ray; vec4 depth_unpack; vec4 world[3]; uvec2 size; uint step_size; uint debug; float strength; uint views;
  uint triangles; uint history; vec4 last_world[3]; vec4 last_ray; float bounce; float shadows;
  uint sparse;  // D-next-30
  uint scale; uint last_scale;  // D-next-36
};
struct Seen { uint key, color, view, pad; };
const uint kCells = 1u << 20;
const uint kProbes = 8u;
const uint kKept = 6000u;  // views
vec3 ToWorld(vec3 p) {
  p -= vec3(world[0].w, world[1].w, world[2].w);
  return p.x * world[0].xyz + p.y * world[1].xyz + p.z * world[2].xyz;
}
uint Hash(uint x) {
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu;
  return x ^ (x >> 16);
}
// The table's place and the cell's key, never 0.
uvec2 CellOf(vec3 at, uint level) {
  ivec3 cell = ivec3(floor(at / (level == 0u ? 0.12 : 0.6)));
  uint h = Hash(uint(cell.x) + Hash(uint(cell.y) + Hash(uint(cell.z) + level * 0x9E3779B9u)));
  return uvec2(h & (kCells - 1u), Hash(h ^ uint(cell.x * 73856093) ^ uint(cell.z * 19349663)) | 1u);
}
uint Pack(vec3 c) {
  uvec3 v = uvec3(clamp(c, 0.0, 1.0) * 1023.0 + 0.5);
  return v.x | v.y << 10 | v.z << 20;
}
vec3 Unpack(uint c) { return vec3(uvec3(c, c >> 10, c >> 20) & 1023u) / 1023.0; }
)";

// A pixel in sixteen, another one in each view, puts its color into its cells, where it is a surface of the scene.
constexpr char kReflectKeep[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform accelerationStructureEXT rt_scene;
layout(binding = 2) uniform sampler2D scene_depth;
layout(binding = 3) uniform sampler2D scene_color;
layout(std430, binding = 4) buffer RtSeen { Seen seen[]; };
void main() {
  uint turn = (views * 7u) & 15u;
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy * 4u + uvec2(turn & 3u, turn >> 2));
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  float d = (texelFetch(scene_depth, pixel, 0).x - depth_unpack.z) * depth_unpack.w;
  float depth = depth_unpack.x / (depth_unpack.y - d);
  if (!(depth > 0.0 && depth < ray.w * 0.999)) return;
  vec3 direction = vec3(((vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) * ray.xy, 1.0);
  float tolerance = max(depth * 0.02, 0.02);
  rayQueryEXT query;
  rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, vec3(0.0), depth - tolerance, direction,
                        depth + tolerance);
  while (rayQueryProceedEXT(query)) {}
  if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionTriangleEXT) return;
  vec3 at = ToWorld(direction * depth);
  vec3 color = texelFetch(scene_color, pixel, 0).rgb;
  for (uint level = 0u; level < 2u; ++level) {
    uvec2 cell = CellOf(at, level);
    uint place = kCells, oldest = cell.x, age = 0u;
    for (uint i = 0u; i < kProbes; ++i) {
      uint p = (cell.x + i) & (kCells - 1u);
      uint found = atomicCompSwap(seen[p].key, 0u, cell.y);
      if (found == 0u || found == cell.y) {
        if (found == 0u) seen[p].view = 0u;
        place = p;
        break;
      }
      if (views - seen[p].view > age) {
        age = views - seen[p].view;
        oldest = p;
      }
    }
    if (place == kCells) {
      place = oldest;
      seen[place].key = cell.y;
      seen[place].view = 0u;
    }
    // The lights change: what was seen lately is averaged over a few pixels, the rest replaced.
    bool fresh = seen[place].view != 0u && views - seen[place].view < 60u;
    vec3 kept = fresh ? mix(Unpack(seen[place].color), color, 0.15) : color;
    seen[place].color = Pack(kept);
    seen[place].view = views;
  }
}
)";

// D-next-18. The shiny materials' normals at their triangles' corners, smooth as the mesh was meant: the triangles that
// share a corner have it at the same position to the bit, whatever their draws. In three steps: the table empty, each
// triangle's normal added at its corners, and each corner's in its mark (bit 0: shiny, bit 1: a cube map's
// material; an octahedral normal above).
constexpr char kReflectNormals[] = R"(
layout(local_size_x = 128) in;
struct Corner { uint key; int x, y, z; };
layout(std430, binding = 1) readonly buffer RtPositions { vec4 positions[]; };
layout(std430, binding = 2) buffer RtMarks { uint marks[]; };
layout(std430, binding = 3) buffer RtCorners { Corner corners[]; };
const uint kCorners = 1u << 17;
uint KeyOf(vec3 p) {
  uvec3 bits = floatBitsToUint(p + 0.0);
  return Hash(bits.x + Hash(bits.y + Hash(bits.z))) | 1u;
}
void main() {
  uint t = gl_GlobalInvocationID.x;
  if (step_size == 0u) {
    if (t < kCorners) corners[t] = Corner(0u, 0, 0, 0);
    return;
  }
  uint first = t * 3u;
  if (t >= triangles || marks[first] == 0u) return;
  vec3 at[3] = vec3[3](positions[first].xyz, positions[first + 1u].xyz, positions[first + 2u].xyz);
  vec3 flat_normal = cross(at[1] - at[0], at[2] - at[0]);
  float area = length(flat_normal);
  flat_normal = area > 1e-12 ? flat_normal / area : vec3(0.0, 0.0, -1.0);
  ivec3 add = ivec3(flat_normal * 4096.0);
  for (uint i = 0u; i < 3u; ++i) {
    uint key = KeyOf(at[i]);
    vec3 normal = flat_normal;
    for (uint probe = 0u; probe < 16u; ++probe) {
      uint p = ((key >> 1) + probe) & (kCorners - 1u);
      if (step_size == 1u) {
        if (area <= 1e-12) break;
        uint found = atomicCompSwap(corners[p].key, 0u, key);
        if (found != 0u && found != key) continue;
        atomicAdd(corners[p].x, add.x);
        atomicAdd(corners[p].y, add.y);
        atomicAdd(corners[p].z, add.z);
        break;
      }
      if (corners[p].key == 0u) break;
      if (corners[p].key != key) continue;
      vec3 sum = vec3(corners[p].x, corners[p].y, corners[p].z);
      // A sharp edge stays one.
      if (dot(sum, sum) > 1.0 && dot(normalize(sum), flat_normal) > 0.3) normal = normalize(sum);
      break;
    }
    if (step_size == 2u) {
      vec2 oct = normal.xy / (abs(normal.x) + abs(normal.y) + abs(normal.z));
      if (normal.z < 0.0) oct = (1.0 - abs(oct.yx)) * vec2(oct.x < 0.0 ? -1.0 : 1.0, oct.y < 0.0 ? -1.0 : 1.0);
      uvec2 packed_normal = uvec2(clamp(oct * 0.5 + 0.5, 0.0, 1.0) * 32767.0 + 0.5);
      marks[first + i] = packed_normal.x << 17 | packed_normal.y << 2 | (marks[first + i] & 3u);
    }
  }
}
)";

// What a ray meets, for the shaders that send them: they have rt_scene, scene_depth, scene_color and RtSeen.
constexpr char kIncoming[] = R"(
const float kReach = 60.0;
float ViewDepth(ivec2 pixel) {
  float d = (texelFetch(scene_depth, pixel, 0).x - depth_unpack.z) * depth_unpack.w;
  float z = depth_unpack.x / (depth_unpack.y - d);
  return z > 0.0 && z < ray.w * 0.999 ? z : 0.0;
}
vec3 ViewPlace(ivec2 pixel, float depth) {
  return vec3(((vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) * ray.xy, 1.0) * depth;
}
// D-next-23. The normal of a surface the scene leaves out (cut out by its alpha: ripped jeans, a fence), from the
// depths beside the pixel, on each axis the nearer one's. 0 where there is none, or past the scene's reach.
vec3 DepthNormal(ivec2 pixel, float depth) {
  if (depth > kSceneReach) return vec3(0.0);
  vec3 here = ViewPlace(pixel, depth), along[2];
  for (int axis = 0; axis < 2; ++axis) {
    ivec2 one = axis == 0 ? ivec2(1, 0) : ivec2(0, 1);
    ivec2 before = max(pixel - one, ivec2(0)), after = min(pixel + one, ivec2(size) - 1);
    float a = before == pixel ? 0.0 : ViewDepth(before), b = after == pixel ? 0.0 : ViewDepth(after);
    if (a <= 0.0 && b <= 0.0) return vec3(0.0);
    bool first = b <= 0.0 || (a > 0.0 && abs(a - depth) < abs(b - depth));
    along[axis] = first ? here - ViewPlace(before, a) : ViewPlace(after, b) - here;
  }
  vec3 normal = cross(along[0], along[1]);
  if (dot(normal, normal) <= 0.0) return vec3(0.0);
  normal = normalize(normal);
  return dot(normal, here) > 0.0 ? -normal : normal;
}
vec3 Remembered(vec3 at, vec3 jitter) {
  at = ToWorld(at);
  for (uint level = 0u; level < 2u; ++level) {
    uvec2 cell = CellOf(at + jitter * (level == 0u ? 0.12 : 0.6), level);
    for (uint i = 0u; i < kProbes; ++i) {
      Seen place = seen[(cell.x + i) & (kCells - 1u)];
      if (place.key == 0u) break;
      uint age = views - place.view;
      if (place.key != cell.y || age >= kKept) continue;
      // The lights change meanwhile: the older, the fainter and the grayer.
      vec3 color = Unpack(place.color);
      float old = smoothstep(100.0, 1500.0, float(age));
      color = mix(color, vec3(dot(color, vec3(0.299, 0.587, 0.114))), old * 0.7);
      return color * (1.0 - old * 0.5) * (1.0 - smoothstep(0.7, 1.0, float(age) / float(kKept)));
    }
  }
  return vec3(0.0);
}
// The light that comes to `origin` from `towards`: the view's own color where the view shows what the ray meets (the
// same surface, or the background where it leaves the scene), else what earlier views showed there.
vec3 Incoming(vec3 origin, vec3 towards, vec3 noise, out float far) {
  rayQueryEXT query;
  rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, origin, 0.0, towards, kReach);
  while (rayQueryProceedEXT(query)) {}
  bool hit = rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT;
  far = hit ? rayQueryGetIntersectionTEXT(query, true) : kReach;
  vec3 at = hit ? origin + towards * far : towards * 1e5;
  vec3 color = vec3(0.0);
  float shown = 0.0;
  if (at.z > ray.z) {
    vec2 uv = at.xy / (at.z * ray.xy) * vec2(0.5, -0.5) + 0.5;
    vec2 edge = min(uv, 1.0 - uv);
    if (min(edge.x, edge.y) > 0.0) {
      ivec2 there = ivec2(uv * vec2(size));
      float seen_depth = ViewDepth(there);
      if (hit ? abs(seen_depth - at.z) <= max(at.z * 0.03, 0.08) : seen_depth <= 0.0) {
        shown = smoothstep(0.0, 0.05, edge.x) * smoothstep(0.0, 0.05, edge.y);
        color = texelFetch(scene_color, there, 0).rgb * shown;
      }
    }
  }
  if (hit && shown < 1.0) color += Remembered(at, fract(noise) - 0.5) * (1.0 - shown);
  return color;
}
)";

// D-next-17. A pixel of the floor (a triangle of the scene at the game's depth that faces the world's up) sends rays to
// where a slightly rough floor mirrors; one of a shiny material (D-next-18), rougher and as much as the material says.
// What a ray hits has no material here, so its color is the view's own where the view shows that point, or else what
// earlier views showed there. Alpha: the pixel's depth, 0 for what does not mirror.
constexpr char kReflect[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform accelerationStructureEXT rt_scene;
layout(binding = 2) uniform sampler2D scene_depth;
layout(binding = 3) uniform sampler2D scene_color;
layout(rgba16f, binding = 4) uniform writeonly image2D out_result;
layout(std430, binding = 5) readonly buffer RtPositions { vec4 positions[]; };
layout(std430, binding = 6) readonly buffer RtSeen { Seen seen[]; };
layout(std430, binding = 7) readonly buffer RtMarks { uint marks[]; };
layout(binding = 8) uniform sampler2D scene_gloss;
layout(r16f, binding = 9) uniform writeonly image2D out_spread;
)";
constexpr char kReflectMain[] = R"(
const int kRays = 1;  // the filter takes its noise: two cost 0.5 to 0.9 ms more (D-next-22)
vec3 CornerNormal(uint mark) {
  vec2 oct = vec2(mark >> 17, (mark >> 2) & 0x7FFFu) / 32767.0 * 2.0 - 1.0;
  vec3 n = vec3(oct, 1.0 - abs(oct.x) - abs(oct.y));
  float under = max(-n.z, 0.0);
  n.xy += vec2(n.x >= 0.0 ? -under : under, n.y >= 0.0 ? -under : under);
  return normalize(n);
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (sparse == 1u) pixel.x = pixel.x * 2 + int((uint(pixel.y) + views) & 1u);
  if (sparse == 2u) pixel = pixel * 2 + ivec2(views & 1u, (views >> 1 ^ views) & 1u);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  vec4 result = vec4(0.0);
  float spread = 0.0;
  float depth = ViewDepth(pixel);
  vec3 direction = vec3(((vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) * ray.xy, 1.0);
  if (depth > 0.0) {
    rayQueryEXT query;
    float tolerance = max(depth * 0.02, 0.02);
    rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, vec3(0.0), depth - tolerance, direction,
                          depth + tolerance);
    while (rayQueryProceedEXT(query)) {}
    if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
      uint first = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true)) * 3u;
      vec3 a = positions[first].xyz, b = positions[first + 1u].xyz, c = positions[first + 2u].xyz;
      vec3 normal = normalize(cross(b - a, c - a));
      if (dot(normal, direction) > 0.0) normal = -normal;
      float is_floor = smoothstep(0.9, 0.98, dot(normal, vec3(world[0].y, world[1].y, world[2].y)));
      bool shiny = marks[first] != 0u;
      if (shiny) {
        vec2 at = rayQueryGetIntersectionBarycentricsEXT(query, true);
        vec3 smooth_normal = CornerNormal(marks[first]) * (1.0 - at.x - at.y) + CornerNormal(marks[first + 1u]) * at.x +
                             CornerNormal(marks[first + 2u]) * at.y;
        if (dot(smooth_normal, normal) < 0.0) smooth_normal = -smooth_normal;
        smooth_normal = normalize(smooth_normal);
        // Seen from behind at a silhouette: as far as the view allows.
        float behind = dot(smooth_normal, normalize(direction));
        if (behind > -0.02) smooth_normal = normalize(smooth_normal - normalize(direction) * (behind + 0.02));
        normal = smooth_normal;
      }
      // How much it mirrors: a floor as polished as a wet one; a cube map's material; what a specular map says, whose
      // low values (skin, cloth) are left out.
      vec4 gloss = texelFetch(scene_gloss, pixel, 0);
      vec3 amount = vec3(is_floor);
      float roughness = 0.06;
      if (gloss.a > 0.0) {
        float most = max(gloss.r, max(gloss.g, gloss.b));
        amount = mix(vec3(1.3), gloss.rgb / max(most, 0.001) * 1.3, 0.5) * smoothstep(0.08, 0.45, most) +
                 ((marks[first] & 2u) != 0u ? 0.35 : 0.0);
      } else if (shiny) {
        amount = vec3(max(is_floor, 0.4));
      }
      if (shiny && (gloss.a > 0.0 || is_floor < 0.5)) roughness = 0.1;
      if (debug == 1u) result = vec4(max(normal * vec3(1.0, 1.0, -1.0), 0.0) * 0.15, depth);
      if (max(amount.r, max(amount.g, amount.b)) > 0.02) {
        vec3 view = normalize(direction);
        vec3 origin = direction * depth + normal * (depth * 0.001 + 0.002);
        vec3 tangent = normalize(cross(normal, abs(normal.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
        vec3 bitangent = cross(normal, tangent);
        // Interleaved gradient noise.
        float noise = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))));
        vec3 sum = vec3(0.0);
        float distance = 0.0;
        for (int i = 0; i < kRays; ++i) {
          float around = 6.2831853 * fract(noise + float(i) / float(kRays));
          float across = roughness * sqrt(fract(noise * 7.13 + (float(i) + 0.5) / float(kRays)));
          vec3 facet = normalize(normal + (tangent * cos(around) + bitangent * sin(around)) * across);
          vec3 mirrored = reflect(view, facet);
          if (dot(mirrored, normal) <= 0.0) continue;
          float far;
          vec3 color = Incoming(origin, mirrored, vec3(noise, fract(noise * 5.37), fract(noise * 11.91)) +
                                                      float(i) * vec3(0.5, 0.25, 0.75), far);
          sum += color;
          distance = max(distance, far);
        }
        // How many pixels the rough surface smears what it mirrors over: a boot on the floor next to none, the roof
        // over it many. The filter takes no more than that.
        spread = 2.0 * roughness * distance / (depth + distance) * float(size.y) / (2.0 * ray.y);
        // Schlick's Fresnel.
        float grazing = pow(1.0 - clamp(dot(-view, normal), 0.0, 1.0), 5.0);
        float fresnel = mix(0.95, 1.3, grazing);
        vec3 mirrored = min(sum / float(kRays), vec3(8.0));
        // Beside a floor in full light black leather would turn white: a material shows at most a quarter of it.
        float bright = max(mirrored.r, max(mirrored.g, mirrored.b)) * 4.0;
        if (is_floor < 0.5) mirrored /= sqrt(1.0 + bright * bright);
        result = vec4(mirrored * fresnel * amount * strength, depth);
        if (debug == 1u) result.rgb = sum / float(kRays) +
                       (shiny ? amount * vec3(0.4, 0.0, 0.0) : vec3(0.0, 0.0, 0.25 * is_floor));
      }
    }
  }
  imageStore(out_result, pixel, result);
  imageStore(out_spread, pixel, vec4(spread));
}
)";

// D-next-30. The pixels between those that sent rays (sparse): the mean of the four nearest that did, at about the
// same depth. Beside each of a checkerboard's; the corners around it with one in four (D-next-36).
constexpr char kReflectFill[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D scene_depth;
layout(rgba16f, binding = 2) uniform image2D out_result;
layout(r16f, binding = 3) uniform image2D out_spread;
float ViewDepth(ivec2 pixel) {
  float d = (texelFetch(scene_depth, pixel, 0).x - depth_unpack.z) * depth_unpack.w;
  float z = depth_unpack.x / (depth_unpack.y - d);
  return z > 0.0 && z < ray.w * 0.999 ? z : 0.0;
}
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 traced = ivec2(views & 1u, (views >> 1 ^ views) & 1u);
  if (sparse == 1u) pixel.x = pixel.x * 2 + int((uint(pixel.y) + views + 1u) & 1u);
  if (any(greaterThanEqual(uvec2(pixel), size)) || (sparse == 2u && (pixel & 1) == traced)) return;
  float depth = ViewDepth(pixel), weights = 0.0, wide = 0.0;
  vec3 sum = vec3(0.0);
  bool any_mirrors = false;
  if (depth > 0.0) {
    for (int i = 0; i < 4; ++i) {
      ivec2 at = pixel + (i < 2 ? ivec2(i * 2 - 1, 0) : ivec2(0, i * 2 - 5));
      if (sparse == 2u) at = ((pixel - traced) >> 1) * 2 + traced + ivec2(i & 1, i >> 1) * 2;
      if (any(lessThan(at, ivec2(0))) || any(greaterThanEqual(at, ivec2(size)))) continue;
      float beside = ViewDepth(at);
      if (beside <= 0.0) continue;
      float weight = exp(-abs(depth / beside - 1.0) * 40.0) + 1e-4;
      vec4 near = imageLoad(out_result, at);
      if (near.a > 0.0) any_mirrors = true;
      sum += near.rgb * weight;
      wide += imageLoad(out_spread, at).x * weight;
      weights += weight;
    }
  }
  imageStore(out_result, pixel, any_mirrors ? vec4(sum / weights, depth) : vec4(0.0));
  imageStore(out_spread, pixel, vec4(any_mirrors ? wide / weights : 0.0));
}
)";

// The rays' noise away: a 5x5 filter among the floor's pixels of about the same depth, twice (steps of 1 and 2), no
// wider than the pixel's own reflection is smeared: near what it mirrors it stays sharp (D-next-21).
constexpr char kReflectBlur[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D reflection;
layout(rgba16f, binding = 2) uniform writeonly image2D out_result;
layout(binding = 3) uniform sampler2D spreads;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  vec4 center = texelFetch(reflection, pixel, 0);
  vec4 result = vec4(0.0);
  if (center.a > 0.0) {
    const float kernel[3] = float[3](0.375, 0.25, 0.0625);
    float wide = max(texelFetch(spreads, pixel, 0).x * 0.5, 0.6);
    float narrow = float(step_size * step_size) / (2.0 * wide * wide);
    vec4 sum = vec4(0.0);
    for (int y = -2; y <= 2; ++y) {
      for (int x = -2; x <= 2; ++x) {
        ivec2 at = clamp(pixel + ivec2(x, y) * int(step_size), ivec2(0), ivec2(size) - 1);
        vec4 near = texelFetch(reflection, at, 0);
        if (near.a <= 0.0) continue;
        float weight = kernel[abs(x)] * kernel[abs(y)] * exp(-abs(center.a / near.a - 1.0) * 12.0 -
                                                                    float(x * x + y * y) * narrow);
        sum += vec4(near.rgb, 1.0) * weight;
      }
    }
    result = vec4(sum.rgb / sum.a, center.a);
  }
  imageStore(out_result, pixel, result);
}
)";

// D-next-19. The light that bounces: every second pixel of the view, on both axes, sends a ray around its surface's
// normal (more towards it, as light falls), and what it meets lights it. One ray, so much noise: averaged with the
// last views' where they showed the same place. out_surface: the normal and the depth, for the filter.
constexpr char kBounce[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform accelerationStructureEXT rt_scene;
layout(binding = 2) uniform sampler2D scene_depth;
layout(binding = 3) uniform sampler2D scene_color;
layout(rgba16f, binding = 4) uniform writeonly image2D out_result;
layout(std430, binding = 5) readonly buffer RtPositions { vec4 positions[]; };
layout(std430, binding = 6) readonly buffer RtSeen { Seen seen[]; };
layout(rgba16f, binding = 7) uniform writeonly image2D out_surface;
layout(binding = 8) uniform sampler2D last_light;
layout(binding = 9) uniform sampler2D last_surface;
)";
constexpr char kLast[] = R"(
float Noise(vec2 at, float turn) {
  return fract(52.9829189 * fract(dot(at, vec2(0.06711056, 0.00583715))) + float(views & 1023u) * turn);
}
// The last views' light at a place of the world, alpha how many they are; 0 where they did not show it.
vec4 Last(vec3 at) {
  vec3 then = vec3(dot(last_world[0], vec4(at, 1.0)), dot(last_world[1], vec4(at, 1.0)),
                   dot(last_world[2], vec4(at, 1.0)));
  if (history == 0u || then.z <= last_ray.z) return vec4(0.0);
  vec2 pixel = (then.xy / (then.z * last_ray.xy) * vec2(0.5, -0.5) + 0.5) * vec2(size) / float(last_scale) -
               0.5 / float(last_scale);
  ivec2 first = ivec2(floor(pixel)), last = ivec2((size + last_scale - 1u) / last_scale) - 1;
  vec2 between = pixel - vec2(first);
  vec4 sum = vec4(0.0);
  float weights = 0.0;
  for (int i = 0; i < 4; ++i) {
    ivec2 there = first + ivec2(i & 1, i >> 1);
    if (any(lessThan(there, ivec2(0))) || any(greaterThan(there, last))) continue;
    vec4 surface = texelFetch(last_surface, there, 0);
    if (surface.w <= 0.0 || abs(surface.w - then.z) > max(then.z * 0.03, 0.05)) continue;
    float weight = ((i & 1) == 1 ? between.x : 1.0 - between.x) * ((i >> 1) == 1 ? between.y : 1.0 - between.y) + 1e-3;
    sum += texelFetch(last_light, there, 0) * weight;
    weights += weight;
  }
  return weights > 0.0 ? sum / weights : vec4(0.0);
}
)";
constexpr char kUnlit[] = R"(
// D-next-50. Whether the draw of the triangle with this first corner is RayTracing::Draw::unlit.
bool Unlit(uint first) { return positions[first].w > positions[first].z * 3.5; }
)";
constexpr char kBounceMain[] = R"(
layout(binding = 10) uniform sampler2D known_surface;  // the shadows' of this view, where step_size is 1
const float kViews = 24.0;  // averaged at the most
void main() {
  // D-next-30. Two pixels beside each other an invocation: where both were seen a while one of them is lit anew, so
  // that no invocation waits for another's ray.
  ivec2 places[2];
  vec4 lasts[2];
  vec3 normals[2], points[2];
  uint due = 0u;
  for (int k = 0; k < 2; ++k) {
    ivec2 place = ivec2(int(gl_GlobalInvocationID.x) * 2 + k, int(gl_GlobalInvocationID.y));
    ivec2 pixel = place * int(scale);
    if (any(greaterThanEqual(uvec2(pixel), size))) continue;
    vec4 result = vec4(0.0), surface = vec4(0.0);
    float depth = ViewDepth(pixel);
    if (depth > 0.0) {
      vec3 direction = vec3(((vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) * ray.xy, 1.0);
      vec3 normal = vec3(0.0);
      bool unlit = false;
      if (step_size == 1u) {
        vec4 known = texelFetch(known_surface, place, 0);
        normal = known.xyz;
        unlit = known.w > 0.0 && dot(normal, normal) < 0.5;
      } else {
        rayQueryEXT query;
        float tolerance = max(depth * 0.02, 0.02);
        rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, vec3(0.0), depth - tolerance, direction,
                              depth + tolerance);
        while (rayQueryProceedEXT(query)) {}
        if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
          uint first = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true)) * 3u;
          vec3 a = positions[first].xyz;
          normal = normalize(cross(positions[first + 1u].xyz - a, positions[first + 2u].xyz - a));
          if (dot(normal, direction) > 0.0) normal = -normal;
          unlit = Unlit(first);
        } else {
          normal = DepthNormal(pixel, depth);
        }
      }
      if (unlit) {
        // D-next-50. No light, and no normal: it gives the surfaces beside it nothing of that in the blur either.
        surface = vec4(0.0, 0.0, 0.0, depth);
      } else if (dot(normal, normal) > 0.5) {
        surface = vec4(normal, depth);
        // A place seen a while is lit anew every second view, a checkerboard of them in each.
        vec4 last = Last(ToWorld(direction * depth));
        if (last.a >= 8.0 && ((uint(place.x + place.y) + views) & 1u) == 0u) {
          result = last;
        } else {
          places[k] = place;
          lasts[k] = last;
          normals[k] = normal;
          points[k] = direction * depth;
          due |= 1u << k;
        }
      }
    }
    imageStore(out_surface, place, surface);
    if ((due >> k & 1u) == 0u) imageStore(out_result, place, result);
  }
  while (due != 0u) {
    int k = findLSB(due);
    due &= due - 1u;
    vec2 place = vec2(places[k]);
    vec3 normal = normals[k];
    vec3 origin = points[k] + normal * (points[k].z * 0.001 + 0.004);
    float up = Noise(place, 0.61803399) * 2.0 - 1.0;
    float around = 6.2831853 * Noise(place + vec2(13.0, 71.0), 0.75487767);
    vec3 towards = normal * 1.001 + vec3(sqrt(1.0 - up * up) * vec2(cos(around), sin(around)), up);
    float far;
    vec3 light = min(Incoming(origin, normalize(towards), vec3(up, around, up * 7.31) + 0.5, far), vec3(4.0));
    // What is near counts more than it would: the game's own ambient light has the far part, and all of it again
    // would gray the view.
    light /= 1.0 + far * far * (1.0 / 64.0);
    // D-next-24. What is nearer than the view's depths tell apart is a surface's own other side: the lips from
    // inside a mouth, whose lit skin is outside.
    light *= smoothstep(0.03, 0.15, far);
    float count = min(lasts[k].a + 1.0, kViews);
    imageStore(out_result, places[k], vec4(mix(lasts[k].rgb, light, 1.0 / count), count));
  }
}
)";

// D-next-20. The shadows of the lights over the stage: two wide ones, one before the band and one behind it, so what is
// close to a surface casts a sharp shadow on it and what is far a soft one. Half the view's
// size and averaged, as the bounced light.
constexpr char kShadow[] = R"(
const float kViews = 10.0;   // averaged at the most
const float kWide = 0.055;   // a light's radius at a distance of 1
const float kFar = 4.0;      // what is farther up casts none: the venue's roof and rig (D-next-44)
void main() {
  // Two pixels an invocation, as the bounced light.
  ivec2 places[2];
  vec4 lasts[2];
  vec3 normals[2], points[2];
  uint due = 0u;
  rayQueryEXT query;
  for (int k = 0; k < 2; ++k) {
    ivec2 place = ivec2(int(gl_GlobalInvocationID.x) * 2 + k, int(gl_GlobalInvocationID.y));
    ivec2 pixel = place * int(scale);
    if (any(greaterThanEqual(uvec2(pixel), size))) continue;
    vec4 result = vec4(0.0), surface = vec4(0.0);
    float depth = ViewDepth(pixel);
    if (depth > 0.0) {
      vec3 direction = vec3(((vec2(pixel) + 0.5) / vec2(size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0)) * ray.xy, 1.0);
      float tolerance = max(depth * 0.02, 0.02);
      rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, vec3(0.0), depth - tolerance, direction,
                            depth + tolerance);
      while (rayQueryProceedEXT(query)) {}
      vec3 normal;
      bool unlit = false;
      if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        uint first = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true)) * 3u;
        vec3 a = positions[first].xyz;
        normal = normalize(cross(positions[first + 1u].xyz - a, positions[first + 2u].xyz - a));
        if (dot(normal, direction) > 0.0) normal = -normal;
        unlit = Unlit(first);
      } else {
        normal = DepthNormal(pixel, depth);
      }
      if (unlit) {
        surface = vec4(0.0, 0.0, 0.0, depth);  // no shadow, as no light in kBounceMain, which takes this from here
      } else if (dot(normal, normal) > 0.5) {
        surface = vec4(normal, depth);
        vec4 last = Last(ToWorld(direction * depth));
        // As the bounced light: a place seen a while in every second view, a checkerboard.
        if (last.a >= 4.0 && ((uint(place.x + place.y) + views) & 1u) == 0u) {
          result = last;
        } else {
          places[k] = place;
          lasts[k] = last;
          normals[k] = normal;
          points[k] = direction * depth;
          due |= 1u << k;
        }
      }
    }
    imageStore(out_surface, place, surface);
    if ((due >> k & 1u) == 0u) imageStore(out_result, place, result);
  }
  while (due != 0u) {
    int k = findLSB(due);
    due &= due - 1u;
    vec2 place = vec2(places[k]);
    float count = min(lasts[k].a + 1.0, kViews);
    float shade = 0.0;
    vec3 origin = points[k] + normals[k] * (points[k].z * 0.001 + 0.006);
    for (int i = 0; i < 2; ++i) {
      // In the world's space, where the light is.
      vec3 light = normalize(i == 0 ? vec3(0.75, 1.0, 0.55) : vec3(-0.55, 1.0, -0.75));
      vec3 across = normalize(cross(light, vec3(0.0, 0.0, 1.0)));
      float around = 6.2831853 * (Noise(place, 0.61803399) + float(i) * 0.5);
      float out_from = kWide * sqrt(Noise(place + vec2(13.0, 71.0) + float(i) * 37.0, 0.75487767));
      vec3 there = normalize(light + (across * cos(around) + cross(light, across) * sin(around)) * out_from);
      vec3 towards = vec3(dot(world[0].xyz, there), dot(world[1].xyz, there), dot(world[2].xyz, there));
      // A surface turned away from it has no light of it to lose.
      float facing = smoothstep(0.05, 0.5, dot(normals[k], towards));
      if (facing <= 0.0) continue;
      rayQueryInitializeEXT(query, rt_scene, gl_RayFlagsOpaqueEXT, 0xFF, origin, 0.0, towards, kFar);
      while (rayQueryProceedEXT(query)) {}
      if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        shade += facing * 0.5 * (1.0 - smoothstep(0.6, 1.0, rayQueryGetIntersectionTEXT(query, true) / kFar));
      }
    }
    imageStore(out_result, places[k], vec4(vec3(mix(lasts[k].r, shade, 1.0 / count)), count));
  }
}
)";

// The noise that is left away: 5x5, three times with steps of 1, 2 and 4, among pixels of about the same surface.
constexpr char kBounceBlur[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D light;
layout(binding = 2) uniform sampler2D surfaces;
layout(rgba16f, binding = 3) uniform writeonly image2D out_result;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy), last = ivec2((size + scale - 1u) / scale) - 1;
  if (any(greaterThan(pixel, last))) return;
  vec4 center = texelFetch(surfaces, pixel, 0);
  vec4 sum = vec4(0.0);
  if (center.w > 0.0) {
    const float kernel[3] = float[3](0.375, 0.25, 0.0625);
    for (int y = -2; y <= 2; ++y) {
      for (int x = -2; x <= 2; ++x) {
        ivec2 at = clamp(pixel + ivec2(x, y) * int(step_size), ivec2(0), last);
        vec4 near = texelFetch(surfaces, at, 0);
        if (near.w <= 0.0) continue;
        float facing = max(dot(near.xyz, center.xyz), 0.0);
        float weight = kernel[abs(x)] * kernel[abs(y)] * facing * facing * exp(-abs(center.w / near.w - 1.0) * 20.0);
        sum += vec4(texelFetch(light, at, 0).rgb, 1.0) * weight;
      }
    }
    sum = vec4(sum.rgb / max(sum.a, 1e-4), 1.0);
  }
  imageStore(out_result, pixel, sum);
}
)";

// Into the view's pixels. What a surface gives back is its own color, which the renderer does not know: the view's
// color there is that and its light's, so half of it, and little where the view is dark: black leather and white cloth
// under the same light have to stay apart (D-next-23).
constexpr char kBounceApply[] = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1) uniform sampler2D light;
layout(binding = 2) uniform sampler2D surfaces;
layout(binding = 3) uniform sampler2D scene_depth;
layout(binding = 4) uniform sampler2D scene_color;
layout(rgba16f, binding = 5) uniform writeonly image2D out_result;
void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pixel), size))) return;
  float d = (texelFetch(scene_depth, pixel, 0).x - depth_unpack.z) * depth_unpack.w;
  float depth = depth_unpack.x / (depth_unpack.y - d);
  vec4 sum = vec4(0.0);
  if (depth > 0.0 && depth < ray.w * 0.999) {
    ivec2 last = ivec2((size + scale - 1u) / scale) - 1;
    for (int i = 0; i < 4; ++i) {
      ivec2 at = min(pixel / int(scale) + ivec2(i & 1, i >> 1), last);
      float near = texelFetch(surfaces, at, 0).w;
      if (near <= 0.0) continue;
      vec2 between = abs(vec2(pixel) / float(scale) - vec2(at));
      float weight = (1.0 - min(between.x, 0.95)) * (1.0 - min(between.y, 0.95));
      sum += vec4(texelFetch(light, at, 0).rgb, 1.0) * weight * exp(-abs(depth / near - 1.0) * 40.0);
    }
  }
  vec3 result = sum.a > 1e-5 ? sum.rgb / sum.a : vec3(0.0);
  // The shadows (D-next-20) are what the color is multiplied by. The game has shadows of its own there, and its light
  // is not all from above: never black.
  if (step_size == 0u) {
    imageStore(out_result, pixel, vec4(vec3(1.0 - min(result.r * 1.25 * shadows, 0.85)), 1.0));
    return;
  }
  if (debug != 2u) {
    vec3 color = texelFetch(scene_color, pixel, 0).rgb;
    float most = max(color.r, max(color.g, color.b));
    vec3 own = 1.2 * most / (most + 0.25) * mix(vec3(1.0), color / max(most, 1e-4), 0.5);
    // Beside a surface in full light nothing turns white, as with the reflections of materials.
    // Its colors a little stronger on what is gray, not on what has a color of its own, as skin (D-next-24).
    float colored = 1.0 - min(color.r, min(color.g, color.b)) / max(most, 1e-4);
    float stronger = mix(1.6, 1.0, smoothstep(0.1, 0.4, colored));
    result = max(mix(vec3(dot(result, vec3(0.299, 0.587, 0.114))), result, stronger), 0.0) * 3.0 * bounce;
    // A third of white at most, and as much more as the strength is over 1.
    float bright = max(result.r, max(result.g, result.b)) * 3.0 / max(bounce, 1.0);
    result = result / sqrt(1.0 + bright * bright) * own;
  }
  imageStore(out_result, pixel, vec4(result, 1.0));
}
)";

// D-next-18. A draw again, with its own vertex shader: its specular map where the view shows it.
constexpr char kGlossPS[] = R"(
layout(std140, binding = 0) uniform RtGloss { vec4 gloss_color; vec4 depth_unpack; };
layout(binding = 1) uniform sampler2DArray gloss_map;
layout(binding = 2) uniform sampler2D scene_depth;
layout(location = GLOSS_LOCATION) in vec4 coordinates;
layout(location = 0) out vec4 color;
void main() {
  vec3 gloss = texture(gloss_map, vec3(coordinates.xy, 0.0)).rgb;
  float d = (texelFetch(scene_depth, ivec2(gl_FragCoord.xy), 0).x - depth_unpack.z) * depth_unpack.w;
  float shown = depth_unpack.x / (depth_unpack.y - d), depth = 1.0 / gl_FragCoord.w;
  if (abs(depth - shown) > max(shown * 0.004, 0.004)) discard;
  color = vec4(gloss * gloss_color.rgb, 1.0);
}
)";

constexpr char kCompositeVS[] = R"(#version 450
void main() {
  vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  gl_Position = vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}
)";
constexpr char kCompositePS[] = R"(#version 450
layout(binding = 0) uniform sampler2D rt_result;
layout(location = 0) out vec4 color;
void main() { color = texelFetch(rt_result, ivec2(gl_FragCoord.xy), 0); }
)";

RefCntAutoPtr<IShader> CreateShader(IRenderDevice* device, SHADER_TYPE type, const char* source, const char* name,
                                    bool ray_query = false) {
  RefCntAutoPtr<IShader> shader;
  GlslStage stage = type == SHADER_TYPE_COMPUTE  ? GlslStage::kCompute
                    : type == SHADER_TYPE_VERTEX ? GlslStage::kVertex
                                                 : GlslStage::kPixel;
  std::vector<uint32_t> spirv = CompileGlsl(stage, source, name, ray_query);
  if (spirv.empty()) return shader;
  ShaderCreateInfo info;
  info.Desc.Name = name;
  info.Desc.ShaderType = type;
  info.Desc.UseCombinedTextureSamplers = true;
  info.ByteCode = spirv.data();
  info.ByteCodeSize = spirv.size() * sizeof(uint32_t);
  device->CreateShader(info, &shader);
  return shader;
}

void Set(IShaderResourceBinding* srb, SHADER_TYPE stage, const char* name, IDeviceObject* object) {
  if (auto* variable = srb->GetVariableByName(stage, name)) variable->Set(object);
}
void SetStatic(IPipelineState* pso, const char* name, IDeviceObject* object) {
  if (auto* variable = pso->GetStaticVariableByName(SHADER_TYPE_COMPUTE, name)) variable->Set(object);
}

RefCntAutoPtr<IBuffer> CreateUniforms(IRenderDevice* device, const char* name, uint64_t size) {
  BufferDesc desc;
  desc.Name = name;
  desc.Size = size;
  desc.Usage = USAGE_DYNAMIC;
  desc.BindFlags = BIND_UNIFORM_BUFFER;
  desc.CPUAccessFlags = CPU_ACCESS_WRITE;
  RefCntAutoPtr<IBuffer> buffer;
  device->CreateBuffer(desc, nullptr, &buffer);
  return buffer;
}

void Upload(IDeviceContext* context, IBuffer* buffer, const void* data, size_t size) {
  void* mapped = nullptr;
  context->MapBuffer(buffer, MAP_WRITE, MAP_FLAG_DISCARD, mapped);
  if (!mapped) return;
  std::memcpy(mapped, data, size);
  context->UnmapBuffer(buffer, MAP_WRITE);
}

RefCntAutoPtr<IPipelineState> CreateCompute(IRenderDevice* device, const char* name, IShader* shader,
                                            std::initializer_list<const char*> dynamic,
                                            std::initializer_list<const char*> sampled = {},
                                            PSO_CREATE_FLAGS flags = PSO_CREATE_FLAG_NONE) {
  ComputePipelineStateCreateInfo info;
  info.PSODesc.Name = name;
  info.PSODesc.PipelineType = PIPELINE_TYPE_COMPUTE;
  info.pCS = shader;
  info.Flags = flags;
  std::vector<ShaderResourceVariableDesc> variables;
  for (const char* variable : dynamic) {
    variables.push_back({SHADER_TYPE_COMPUTE, variable, SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC});
  }
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_STATIC;
  info.PSODesc.ResourceLayout.Variables = variables.data();
  info.PSODesc.ResourceLayout.NumVariables = uint32_t(variables.size());
  SamplerDesc point;
  point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
  std::vector<ImmutableSamplerDesc> samplers;
  for (const char* texture : sampled) samplers.push_back({SHADER_TYPE_COMPUTE, texture, point});
  info.PSODesc.ResourceLayout.ImmutableSamplers = samplers.data();
  info.PSODesc.ResourceLayout.NumImmutableSamplers = uint32_t(samplers.size());
  RefCntAutoPtr<IPipelineState> pso;
  device->CreateComputePipelineState(info, &pso);
  return pso;
}

}  // namespace

RayTracing::Debug RayTracing::ParseDebug(std::string_view name) {
  if (name.empty() || name == "off") return Debug::kOff;
  if (name == "distance") return Debug::kDistance;
  if (name == "normals") return Debug::kNormals;
  if (name == "match") return Debug::kMatch;
  if (name == "bounce") return Debug::kBounce;
  if (name == "shadows") return Debug::kShadows;
  if (name == "reflections") return Debug::kReflections;
  REXLOG_WARN("[native_x_renderer] native_x_renderer_ray_tracing_debug \"{}\" unknown: off", name);
  return Debug::kOff;
}

bool RayTracing::Wanted() {
  // Once: ao_rays changes while the game runs, and what was made without ray tracing cannot serve it later.
  static const bool wanted =
      ParseDebug(GetSettings().ray_tracing_debug.Get()) != Debug::kOff || GetSettings().reflections.Get() > 0.0 ||
      GetSettings().bounced_light.Get() > 0.0 || GetSettings().ray_shadows.Get() > 0.0 ||
      (GetSettings().ao_rays.Get() > 0 &&
       AmbientOcclusion::ParseQuality(GetSettings().ao.Get()) != AmbientOcclusion::Quality::kOff);
  return wanted;
}

bool RayTracing::Initialize(IRenderDevice* device, Debug debug) {
  if (device->GetDeviceInfo().Features.RayTracing != DEVICE_FEATURE_STATE_ENABLED ||
      !(device->GetAdapterInfo().RayTracing.CapFlags & RAY_TRACING_CAP_FLAG_INLINE_RAY_TRACING)) {
    REXLOG_WARN("[native_x_renderer] ray tracing: the graphics card or its driver has no ray queries: off");
    return false;
  }
  device_ = device;
  expand_constants_ = CreateUniforms(device, "NativeXRenderer ray tracing indices constants", sizeof(ExpandConstants));
  near_constants_ = CreateUniforms(device, "NativeXRenderer ray tracing reach constants", sizeof(NearConstants));
  draw_constants_ = CreateUniforms(device, "NativeXRenderer ray tracing draw constants", sizeof(DrawConstants));
  trace_constants_ = CreateUniforms(device, "NativeXRenderer ray tracing constants", sizeof(TraceConstants));
  BufferDesc desc;
  desc.Name = "NativeXRenderer ray tracing counters";
  desc.Size = kCounters * 4;
  desc.BindFlags = BIND_UNORDERED_ACCESS | BIND_SHADER_RESOURCE;
  desc.Mode = BUFFER_MODE_RAW;
  const uint32_t zeros[kCounters] = {};
  BufferData initial{zeros, sizeof(zeros)};
  device->CreateBuffer(desc, &initial, &counters_);
  desc.Name = "NativeXRenderer ray tracing no indices";
  device->CreateBuffer(desc, &initial, &no_indices_);
  desc.Name = "NativeXRenderer ray tracing counters read back";
  desc.Usage = USAGE_STAGING;
  desc.BindFlags = BIND_NONE;
  desc.Mode = BUFFER_MODE_UNDEFINED;
  desc.CPUAccessFlags = CPU_ACCESS_READ;
  for (auto& readback : readbacks_) device->CreateBuffer(desc, nullptr, &readback);

  auto expand = CreateShader(device, SHADER_TYPE_COMPUTE, kExpand, "NativeXRenderer ray tracing indices");
  auto near = CreateShader(device, SHADER_TYPE_COMPUTE, kNear, "NativeXRenderer ray tracing reach");
  auto trace = CreateShader(device, SHADER_TYPE_COMPUTE, kTrace, "NativeXRenderer ray tracing debug", true);
  if (!expand || !near || !trace || !expand_constants_ || !near_constants_ || !draw_constants_ || !trace_constants_ ||
      !counters_ || !no_indices_ || !readbacks_.back()) {
    REXLOG_ERROR("[native_x_renderer] ray tracing could not be set up: off");
    return false;
  }
  expand_.pso = CreateCompute(device, "NativeXRenderer ray tracing indices", expand,
                              {"RtSource", "RtIndices", "RtMarks"});
  trace_.pso = CreateCompute(device, "NativeXRenderer ray tracing debug", trace,
                             {"rt_scene", "scene_depth", "out_result", "RtPositions"}, {"scene_depth"});
  near_.pso = CreateCompute(device, "NativeXRenderer ray tracing reach", near, {"RtPositions"});
  if (!expand_.pso || !near_.pso || !trace_.pso) {
    REXLOG_ERROR("[native_x_renderer] ray tracing: no pipelines: off");
    return false;
  }
  SetStatic(expand_.pso, "RtExpand", expand_constants_);
  SetStatic(near_.pso, "RtNear", near_constants_);
  near_.pso->CreateShaderResourceBinding(&near_.srb, true);
  SetStatic(trace_.pso, "RtTrace", trace_constants_);
  SetStatic(trace_.pso, "RtCounters", counters_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
  trace_.pso->CreateShaderResourceBinding(&trace_.srb, true);
  if (!near_.srb || !trace_.srb) return false;
  debug_ = debug;
  active_ = true;
  static const char* const kNames[] = {"off", "the rays' distance", "the triangles' normals",
                                       "the rays against the game's depth",
                                       "the reflections alone, whole, on the floor in blue"};
  REXLOG_INFO("[native_x_renderer] ray tracing (D-next-15): the main 3D view's scene in an acceleration structure, "
              "built for every view; debug view: {}",
              kNames[int(debug)]);
  return true;
}

void RayTracing::SetBuffers(IBufferView* shared_memory, uint32_t system_size, uint32_t bool_loop_size,
                            uint32_t fetch_size) {
  shared_memory_ = shared_memory;
  sizes_ = {system_size, bool_loop_size, fetch_size};
  static const char* const kNames[] = {"NativeXRenderer ray tracing system constants",
                                       "NativeXRenderer ray tracing bool/loop constants",
                                       "NativeXRenderer ray tracing fetch constants"};
  for (size_t i = 0; i < constants_.size(); ++i) constants_[i] = CreateUniforms(device_, kNames[i], sizes_[i]);
}

RayTracing::VertexPipeline* RayTracing::PipelineFor(IShader* shader, uint32_t float_size) {
  auto [it, added] = pipelines_.try_emplace(shader);
  if (added) {
    it->second = std::make_unique<VertexPipeline>();
    VertexPipeline& p = *it->second;
    p.float_constants =
        CreateUniforms(device_, "NativeXRenderer ray tracing float constants", std::max(float_size, 16u));
    p.pso = CreateCompute(device_, shader->GetDesc().Name, shader, {"RtIndices", "RtPositions"}, {},
                          PSO_CREATE_FLAG_ASYNCHRONOUS);
    p.failed = !p.pso || !p.float_constants;
  }
  VertexPipeline& p = *it->second;
  if (p.failed) return nullptr;
  if (p.ready) return &p;
  PIPELINE_STATE_STATUS status = p.pso->GetStatus();
  if (status == PIPELINE_STATE_STATUS_COMPILING) return nullptr;
  if (status == PIPELINE_STATE_STATUS_READY) {
    SetStatic(p.pso, "XeSharedMemory", shared_memory_);
    SetStatic(p.pso, "XeSystemConstants", constants_[0]);
    SetStatic(p.pso, "XeBoolLoopConstants", constants_[1]);
    SetStatic(p.pso, "XeFetchConstants", constants_[2]);
    SetStatic(p.pso, "XeFloatConstants", p.float_constants);
    SetStatic(p.pso, "RtDraw", draw_constants_);
    p.pso->CreateShaderResourceBinding(&p.srb, true);
  }
  p.ready = p.srb != nullptr;
  p.failed = !p.ready;
  if (p.failed) REXLOG_ERROR("[native_x_renderer] ray tracing: {}: no pipeline", shader->GetDesc().Name);
  return p.ready ? &p : nullptr;
}

void RayTracing::Add(Draw draw, const void* floats, const void* system, const void* bool_loop, const void* fetch) {
  const uint32_t triangles = draw.strip ? (draw.vertex_count < 3 ? 0 : draw.vertex_count - 2) : draw.vertex_count / 3;
  if (!triangles) return;
  if (view_->triangles + triangles > kMaxTriangles) return Skipped(kSkipFull);
  draw.data = view_->data.size();
  auto append = [this](const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    view_->data.insert(view_->data.end(), bytes, bytes + size);
  };
  append(floats, draw.float_size);
  append(system, sizes_[0]);
  append(bool_loop, sizes_[1]);
  append(fetch, sizes_[2]);
  view_->triangles += triangles;
  if (draw.gloss.map) draw.gloss.pipeline = GlossPipelineFor(draw);
  view_->draws.push_back(draw);
}

RayTracing::GlossPipeline* RayTracing::GlossPipelineFor(const Draw& draw) {
  auto [it, added] = gloss_pipelines_.try_emplace({draw.gloss.shader, draw.gloss.location, draw.strip});
  GlossPipeline& p = it->second;
  if (p.failed) return nullptr;
  if (p.srb) return &p;
  if (added) {
    const std::string source = std::string("#version 450\n#define GLOSS_LOCATION ") +
                               std::to_string(draw.gloss.location) + "\n" + kGlossPS;
    auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, source.c_str(), "NativeXRenderer reflections specular map");
    p.float_constants =
        CreateUniforms(device_, "NativeXRenderer reflections float constants", std::max(draw.float_size, 16u));
    GraphicsPipelineStateCreateInfo info;
    info.PSODesc.Name = "NativeXRenderer reflections specular map";
    info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
    info.Flags = PSO_CREATE_FLAG_ASYNCHRONOUS | PSO_CREATE_FLAG_IGNORE_MISSING_VARIABLES;
    info.GraphicsPipeline.NumRenderTargets = 1;
    info.GraphicsPipeline.RTVFormats[0] = TEX_FORMAT_RGBA8_UNORM;
    info.GraphicsPipeline.PrimitiveTopology =
        draw.strip ? PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
    info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
    info.pVS = draw.gloss.shader;
    info.pPS = ps;
    SamplerDesc linear, point;
    linear.AddressU = linear.AddressV = TEXTURE_ADDRESS_WRAP;
    point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
    const ImmutableSamplerDesc samplers[] = {{SHADER_TYPE_PIXEL, "gloss_map", linear},
                                             {SHADER_TYPE_PIXEL, "scene_depth", point}};
    const ShaderResourceVariableDesc variables[] = {
        {SHADER_TYPE_PIXEL, "gloss_map", SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC},
        {SHADER_TYPE_PIXEL, "scene_depth", SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC}};
    info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_STATIC;
    info.PSODesc.ResourceLayout.Variables = variables;
    info.PSODesc.ResourceLayout.NumVariables = 2;
    info.PSODesc.ResourceLayout.ImmutableSamplers = samplers;
    info.PSODesc.ResourceLayout.NumImmutableSamplers = 2;
    if (ps && p.float_constants) device_->CreateGraphicsPipelineState(info, &p.pso);
    p.failed = !p.pso;
    return nullptr;
  }
  const PIPELINE_STATE_STATUS status = p.pso->GetStatus();
  if (status == PIPELINE_STATE_STATUS_COMPILING) return nullptr;
  if (status == PIPELINE_STATE_STATUS_READY) {
    auto set = [&p](SHADER_TYPE stage, const char* name, IDeviceObject* object) {
      if (auto* variable = p.pso->GetStaticVariableByName(stage, name)) variable->Set(object);
    };
    set(SHADER_TYPE_VERTEX, "XeSharedMemory", shared_memory_);
    set(SHADER_TYPE_VERTEX, "XeSystemConstants", constants_[0]);
    set(SHADER_TYPE_VERTEX, "XeBoolLoopConstants", constants_[1]);
    set(SHADER_TYPE_VERTEX, "XeFetchConstants", constants_[2]);
    set(SHADER_TYPE_VERTEX, "XeFloatConstants", p.float_constants);
    set(SHADER_TYPE_PIXEL, "RtGloss", gloss_constants_);
    p.pso->CreateShaderResourceBinding(&p.srb, true);
  }
  p.failed = !p.srb;
  if (p.failed) REXLOG_ERROR("[native_x_renderer] reflections: no specular map pipeline");
  return p.failed ? nullptr : &p;
}

void RayTracing::Clear() {
  view_->draws.clear();
  view_->data.clear();
  view_->triangles = 0;
  world_vote_.Clear();
}

std::shared_ptr<const RayTracing::View> RayTracing::Take(const AmbientOcclusion::Camera& camera, bool keep) {
  std::shared_ptr<View> view =
      keep ? std::make_shared<View>(*view_) : std::exchange(view_, std::make_shared<View>());
  for (Draw& draw : view->draws) {
    if (draw.view_scale[0] > 0.0f) continue;
    draw.view_scale[0] = camera.tan_half_fov_x;
    draw.view_scale[1] = camera.tan_half_fov_y;
  }
  view->world = world_vote_.Result();
  if (!keep) world_vote_.Clear();
  view_->draws.reserve(view->draws.size());
  view_->data.reserve(view->data.size());
  ++views_;
  draws_ += view->draws.size();
  triangles_ += view->triangles;
  return view;
}

bool RayTracing::Reserve(uint32_t triangles) {
  if (triangles <= capacity_) return true;
  uint32_t capacity = std::max(capacity_, kFirstCapacity);
  while (capacity < triangles) capacity *= 2;
  capacity_ = 0;
  auto create = [this](RefCntAutoPtr<IBuffer>& buffer, const char* name, uint64_t size, BIND_FLAGS flags) {
    buffer.Release();
    BufferDesc desc;
    desc.Name = name;
    desc.Size = size;
    desc.BindFlags = flags;
    if (flags & BIND_SHADER_RESOURCE) desc.Mode = BUFFER_MODE_RAW;
    device_->CreateBuffer(desc, nullptr, &buffer);
    return buffer != nullptr;
  };
  blas_.Release();
  tlas_.Release();
  BLASTriangleDesc triangle_desc;
  triangle_desc.GeometryName = kGeometry;
  triangle_desc.MaxVertexCount = capacity * 3;
  triangle_desc.VertexValueType = VT_FLOAT32;
  triangle_desc.VertexComponentCount = 3;
  triangle_desc.MaxPrimitiveCount = capacity;
  BottomLevelASDesc blas;
  blas.Name = "NativeXRenderer ray tracing scene";
  blas.Flags = RAYTRACING_BUILD_AS_PREFER_FAST_BUILD;
  blas.pTriangles = &triangle_desc;
  blas.TriangleCount = 1;
  device_->CreateBLAS(blas, &blas_);
  TopLevelASDesc tlas;
  tlas.Name = "NativeXRenderer ray tracing instances";
  tlas.MaxInstanceCount = 1;
  tlas.Flags = RAYTRACING_BUILD_AS_PREFER_FAST_BUILD;
  device_->CreateTLAS(tlas, &tlas_);
  const uint64_t vertices = uint64_t(capacity) * 3;
  if (!blas_ || !tlas_ ||
      !create(indices_, "NativeXRenderer ray tracing indices", vertices * 4,
              BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS) ||
      !create(marks_, "NativeXRenderer ray tracing shiny triangles", vertices * 4,
              BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS) ||
      !create(positions_, "NativeXRenderer ray tracing positions", vertices * 16,
              BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS | BIND_RAY_TRACING) ||
      !create(scratch_, "NativeXRenderer ray tracing scratch",
              std::max(blas_->GetScratchBufferSizes().Build, tlas_->GetScratchBufferSizes().Build),
              BIND_RAY_TRACING) ||
      !create(instances_, "NativeXRenderer ray tracing instance data", TLAS_INSTANCE_DATA_SIZE, BIND_RAY_TRACING)) {
    REXLOG_ERROR("[native_x_renderer] ray tracing: no memory for a scene of {} triangles: off", capacity);
    return false;
  }
  capacity_ = capacity;
  REXLOG_INFO("[native_x_renderer] ray tracing: room for {} triangles: positions {} MB, indices {} MB, scratch {} MB",
              capacity, vertices * 16 >> 20, vertices * 4 >> 20, scratch_->GetDesc().Size >> 20);
  return true;
}

void RayTracing::MakePositions(IDeviceContext* context, std::shared_ptr<const View> taken) {
  const View& view = *taken;
  built_view_ = std::move(taken);
  built_triangles_ = 0;
  if (failed_ || view.draws.empty()) return;
  if (!Reserve(view.triangles)) {
    failed_ = true;
    return;
  }
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  // The states are set once here, so that the dispatches run without a barrier between them: each writes its own part.
  std::vector<StateTransitionDesc> barriers;
  barriers.push_back({indices_, RESOURCE_STATE_UNKNOWN, RESOURCE_STATE_UNORDERED_ACCESS,
                      STATE_TRANSITION_FLAG_UPDATE_STATE});
  barriers.push_back({marks_, RESOURCE_STATE_UNKNOWN, RESOURCE_STATE_UNORDERED_ACCESS,
                      STATE_TRANSITION_FLAG_UPDATE_STATE});
  barriers.push_back({no_indices_, RESOURCE_STATE_UNKNOWN, RESOURCE_STATE_SHADER_RESOURCE,
                      STATE_TRANSITION_FLAG_UPDATE_STATE});
  for (const Draw& draw : view.draws) {
    IBuffer* source = draw.index_buffer ? draw.index_buffer : no_indices_.RawPtr();
    auto& srb = expand_srbs_[source];
    if (!srb) {
      expand_.pso->CreateShaderResourceBinding(&srb, true);
      Set(srb, SHADER_TYPE_COMPUTE, "RtSource", source->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    }
    bool listed = !draw.index_buffer || (source->GetState() & RESOURCE_STATE_SHADER_RESOURCE);
    for (const StateTransitionDesc& barrier : barriers) listed = listed || barrier.pResource == source;
    if (!listed) {
      barriers.push_back({source, RESOURCE_STATE_UNKNOWN,
                          RESOURCE_STATE_SHADER_RESOURCE | RESOURCE_STATE_INDEX_BUFFER,
                          STATE_TRANSITION_FLAG_UPDATE_STATE});
    }
  }
  context->TransitionResourceStates(uint32_t(barriers.size()), barriers.data());
  context->SetPipelineState(expand_.pso);
  uint32_t first = 0;
  for (const Draw& draw : view.draws) {
    const uint32_t triangles = draw.strip ? draw.vertex_count - 2 : draw.vertex_count / 3;
    ExpandConstants constants{uint32_t(draw.index_offset), triangles, first,
                              (draw.index_buffer ? kIndexed : 0) | (draw.index_16bit ? kIndex16 : 0) |
                                  (draw.strip ? kStrip : 0) | (draw.restart ? kRestart : 0) |
                                  (draw.shiny ? kShiny | kCube : 0) | (draw.gloss.pipeline ? kShiny : 0)};
    first += triangles * 3;
    Upload(context, expand_constants_, &constants, sizeof(constants));
    IShaderResourceBinding* srb = expand_srbs_[draw.index_buffer ? draw.index_buffer : no_indices_.RawPtr()];
    Set(srb, SHADER_TYPE_COMPUTE, "RtIndices", indices_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
    Set(srb, SHADER_TYPE_COMPUTE, "RtMarks", marks_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
    context->CommitShaderResources(srb, RESOURCE_STATE_TRANSITION_MODE_NONE);
    context->DispatchCompute(DispatchComputeAttribs((triangles + 63) / 64, 1, 1));
  }

  StateTransitionDesc ready[] = {
      {indices_, RESOURCE_STATE_UNKNOWN, RESOURCE_STATE_SHADER_RESOURCE, STATE_TRANSITION_FLAG_UPDATE_STATE},
      {positions_, RESOURCE_STATE_UNKNOWN, RESOURCE_STATE_UNORDERED_ACCESS, STATE_TRANSITION_FLAG_UPDATE_STATE}};
  context->TransitionResourceStates(2, ready);
  first = 0;
  for (const Draw& draw : view.draws) {
    const uint32_t vertices = (draw.strip ? draw.vertex_count - 2 : draw.vertex_count / 3) * 3;
    DrawConstants constants{first, first + vertices - 1, {},
                            {draw.view_scale[0], draw.view_scale[1], 0.0f, 0.0f},
                            {0.0f, 0.0f, 1.0f, float(draw.undrawn + (draw.unlit ? 4 : 0))}};
    first += vertices;
    const uint8_t* data = view.data.data() + draw.data;
    if (draw.float_size) Upload(context, draw.pipeline->float_constants, data, draw.float_size);
    data += draw.float_size;
    for (size_t i = 0; i < constants_.size(); ++i) {
      Upload(context, constants_[i], data, sizes_[i]);
      data += sizes_[i];
    }
    Upload(context, draw_constants_, &constants, sizeof(constants));
    IShaderResourceBinding* srb = draw.pipeline->srb;
    Set(srb, SHADER_TYPE_COMPUTE, "RtIndices", indices_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    Set(srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
    context->SetPipelineState(draw.pipeline->pso);
    context->CommitShaderResources(srb, RESOURCE_STATE_TRANSITION_MODE_NONE);
    context->DispatchCompute(DispatchComputeAttribs((vertices + 63) / 64, 1, 1));
  }
  built_triangles_ = view.triangles;

  const NearConstants near{built_triangles_, kSceneReach, {}};
  Upload(context, near_constants_, &near, sizeof(near));
  // Each draw's positions written before they are read.
  StateTransitionDesc written{positions_, RESOURCE_STATE_UNORDERED_ACCESS, RESOURCE_STATE_UNORDERED_ACCESS,
                              STATE_TRANSITION_FLAG_UPDATE_STATE};
  context->TransitionResourceStates(1, &written);
  Set(near_.srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
  context->SetPipelineState(near_.pso);
  context->CommitShaderResources(near_.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs((built_triangles_ + 63) / 64, 1, 1));
}

void RayTracing::Build(IDeviceContext* context) {
  if (!built_triangles_) return;
  BLASBuildTriangleData triangles;
  triangles.GeometryName = kGeometry;
  triangles.pVertexBuffer = positions_;
  triangles.VertexStride = 16;
  triangles.VertexCount = built_triangles_ * 3;
  triangles.VertexValueType = VT_FLOAT32;
  triangles.VertexComponentCount = 3;
  triangles.PrimitiveCount = built_triangles_;
  triangles.Flags = RAYTRACING_GEOMETRY_FLAG_OPAQUE;
  BuildBLASAttribs blas;
  blas.pBLAS = blas_;
  blas.BLASTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  blas.GeometryTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  blas.pTriangleData = &triangles;
  blas.TriangleDataCount = 1;
  blas.pScratchBuffer = scratch_;
  blas.ScratchBufferTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  context->BuildBLAS(blas);
  TLASBuildInstanceData instance;
  instance.InstanceName = kGeometry;
  instance.pBLAS = blas_;
  instance.Flags = RAYTRACING_INSTANCE_TRIANGLE_FACING_CULL_DISABLE | RAYTRACING_INSTANCE_FORCE_OPAQUE;
  BuildTLASAttribs tlas;
  tlas.pTLAS = tlas_;
  tlas.TLASTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  tlas.BLASTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  tlas.pInstances = &instance;
  tlas.InstanceCount = 1;
  tlas.pInstanceBuffer = instances_;
  tlas.InstanceBufferTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  tlas.pScratchBuffer = scratch_;
  tlas.ScratchBufferTransitionMode = RESOURCE_STATE_TRANSITION_MODE_TRANSITION;
  context->BuildTLAS(tlas);
}

RayTracing::Pass* RayTracing::CompositePass(TEXTURE_FORMAT format, Blend how) {
  auto [it, added] = composite_.try_emplace({format, how});
  Pass& pass = it->second;
  if (!added) return pass.srb ? &pass : nullptr;
  auto vs = CreateShader(device_, SHADER_TYPE_VERTEX, kCompositeVS, "NativeXRenderer ray tracing debug VS");
  auto ps = CreateShader(device_, SHADER_TYPE_PIXEL, kCompositePS, "NativeXRenderer ray tracing debug PS");
  if (!vs || !ps) return nullptr;
  GraphicsPipelineStateCreateInfo info;
  info.PSODesc.Name = "NativeXRenderer ray tracing debug composite";
  info.PSODesc.PipelineType = PIPELINE_TYPE_GRAPHICS;
  info.GraphicsPipeline.NumRenderTargets = 1;
  info.GraphicsPipeline.RTVFormats[0] = format;
  info.GraphicsPipeline.PrimitiveTopology = PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.GraphicsPipeline.RasterizerDesc.CullMode = CULL_MODE_NONE;
  info.GraphicsPipeline.DepthStencilDesc.DepthEnable = False;
  if (how != Blend::kReplace) {
    // A screen: the reflection takes what the color leaves below 1, so nothing burns out.
    RenderTargetBlendDesc& blend = info.GraphicsPipeline.BlendDesc.RenderTargets[0];
    blend.BlendEnable = True;
    blend.SrcBlend = how == Blend::kAdd ? BLEND_FACTOR_INV_DEST_COLOR : BLEND_FACTOR_ZERO;
    blend.DestBlend = how == Blend::kAdd ? BLEND_FACTOR_ONE : BLEND_FACTOR_SRC_COLOR;
    blend.SrcBlendAlpha = BLEND_FACTOR_ZERO;
    blend.DestBlendAlpha = BLEND_FACTOR_ONE;
  }
  info.pVS = vs;
  info.pPS = ps;
  SamplerDesc point;
  point.MinFilter = point.MagFilter = point.MipFilter = FILTER_TYPE_POINT;
  ImmutableSamplerDesc sampler{SHADER_TYPE_PIXEL, "rt_result", point};
  info.PSODesc.ResourceLayout.DefaultVariableType = SHADER_RESOURCE_VARIABLE_TYPE_DYNAMIC;
  info.PSODesc.ResourceLayout.ImmutableSamplers = &sampler;
  info.PSODesc.ResourceLayout.NumImmutableSamplers = 1;
  device_->CreateGraphicsPipelineState(info, &pass.pso);
  if (pass.pso) pass.pso->CreateShaderResourceBinding(&pass.srb, true);
  return pass.srb ? &pass : nullptr;
}

void RayTracing::DrawDebug(IDeviceContext* context, ITextureView* color, ITextureView* depth,
                           const AmbientOcclusion::Camera& camera, float z_min, float z_max) {
  if (!built_triangles_ || !color || !depth) return;
  Pass* composite = CompositePass(color->GetDesc().Format, Blend::kReplace);
  if (!composite) return;
  const TextureDesc& target = color->GetTexture()->GetDesc();
  if (!ResultTexture(result_, "NativeXRenderer ray tracing debug", target.Width, target.Height,
                     TEX_FORMAT_RGBA8_UNORM)) {
    return;
  }
  TraceConstants constants{};
  constants.ray[0] = camera.tan_half_fov_x;
  constants.ray[1] = camera.tan_half_fov_y;
  constants.ray[2] = camera.near_plane;
  constants.ray[3] = std::min(camera.far_plane, 1e6f);
  constants.depth_unpack[0] = camera.linearize_mul;
  constants.depth_unpack[1] = camera.linearize_add;
  constants.depth_unpack[2] = z_min;
  constants.depth_unpack[3] = z_max != z_min ? 1.0f / (z_max - z_min) : 1.0f;
  constants.size[0] = target.Width;
  constants.size[1] = target.Height;
  constants.mode = uint32_t(debug_);
  Upload(context, trace_constants_, &constants, sizeof(constants));
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  Set(trace_.srb, SHADER_TYPE_COMPUTE, "rt_scene", tlas_);
  Set(trace_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(trace_.srb, SHADER_TYPE_COMPUTE, "out_result", result_->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
  Set(trace_.srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
  context->SetPipelineState(trace_.pso);
  context->CommitShaderResources(trace_.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs((target.Width + 7) / 8, (target.Height + 7) / 8, 1));
  ReadCounters(context);
  Composite(context, *composite, color, result_->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
}

bool RayTracing::ResultTexture(RefCntAutoPtr<ITexture>& texture, const char* name, uint32_t width, uint32_t height,
                               TEXTURE_FORMAT format) {
  if (texture && texture->GetDesc().Width == width && texture->GetDesc().Height == height) return true;
  texture.Release();
  TextureDesc desc;
  desc.Name = name;
  desc.Type = RESOURCE_DIM_TEX_2D;
  desc.Width = width;
  desc.Height = height;
  desc.Format = format;
  desc.BindFlags = BIND_SHADER_RESOURCE |
                   (std::addressof(texture) == std::addressof(gloss_) ? BIND_RENDER_TARGET : BIND_UNORDERED_ACCESS);
  device_->CreateTexture(desc, nullptr, &texture);
  return texture != nullptr;
}

void RayTracing::Composite(IDeviceContext* context, Pass& pass, ITextureView* color, ITextureView* result) {
  const TextureDesc& target = color->GetTexture()->GetDesc();
  context->SetRenderTargets(1, &color, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  Viewport viewport;
  viewport.Width = float(target.Width);
  viewport.Height = float(target.Height);
  viewport.MaxDepth = 1.0f;
  context->SetViewports(1, &viewport, 0, 0);
  Set(pass.srb, SHADER_TYPE_PIXEL, "rt_result", result);
  context->SetPipelineState(pass.pso);
  context->CommitShaderResources(pass.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  DrawAttribs draw;
  draw.NumVertices = 3;
  context->Draw(draw);
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

// The counters only grow (32 bits, wrapping): what a trace added is the difference from the one read before it.
bool RayTracing::InitializeReflections() {
  if (!active_) return false;
  reflect_constants_ = CreateUniforms(device_, "NativeXRenderer reflections constants", sizeof(ReflectConstants));
  BufferDesc desc;
  desc.Name = "NativeXRenderer reflections seen places";
  desc.Size = uint64_t(kSeenCells) * 16;
  desc.BindFlags = BIND_UNORDERED_ACCESS | BIND_SHADER_RESOURCE;
  desc.Mode = BUFFER_MODE_RAW;
  const std::vector<uint8_t> zeros(size_t(desc.Size), 0);
  BufferData initial{zeros.data(), desc.Size};
  device_->CreateBuffer(desc, &initial, &seen_);
  const std::string rays = std::string("#version 460\n#extension GL_EXT_ray_query : require\n") +
                           "const float kSceneReach = " + std::to_string(kSceneReach) + ";\n" + kReflectCommon;
  auto trace = CreateShader(device_, SHADER_TYPE_COMPUTE,
                            (rays + kReflect + kIncoming + kReflectMain).c_str(), "NativeXRenderer reflections",
                            true);
  auto keep = CreateShader(device_, SHADER_TYPE_COMPUTE, (rays + kReflectKeep).c_str(),
                           "NativeXRenderer reflections seen places", true);
  auto blur = CreateShader(device_, SHADER_TYPE_COMPUTE,
                           (std::string("#version 450\n") + kReflectCommon + kReflectBlur).c_str(),
                           "NativeXRenderer reflections blur");
  gloss_constants_ = CreateUniforms(device_, "NativeXRenderer reflections specular map constants",
                                    sizeof(GlossConstants));
  auto normals = CreateShader(device_, SHADER_TYPE_COMPUTE,
                              (std::string("#version 450\n") + kReflectCommon + kReflectNormals).c_str(),
                              "NativeXRenderer reflections normals");
  desc.Name = "NativeXRenderer reflections normals";
  desc.Size = uint64_t(kCornerCells) * 16;
  device_->CreateBuffer(desc, nullptr, &corners_);
  if (trace && keep && blur && normals && reflect_constants_ && seen_ && corners_ && gloss_constants_) {
    normals_.pso = CreateCompute(device_, "NativeXRenderer reflections normals", normals, {"RtPositions", "RtMarks"});
    reflect_keep_.pso = CreateCompute(device_, "NativeXRenderer reflections seen places", keep,
                                      {"rt_scene", "scene_depth", "scene_color"}, {"scene_depth", "scene_color"});
    reflect_blur_.pso = CreateCompute(device_, "NativeXRenderer reflections blur", blur,
                                      {"reflection", "spreads", "out_result"}, {"reflection", "spreads"});
    if (auto fill = CreateShader(device_, SHADER_TYPE_COMPUTE,
                                 (std::string("#version 450\n") + kReflectCommon + kReflectFill).c_str(),
                                 "NativeXRenderer reflections between")) {
      reflect_fill_.pso = CreateCompute(device_, "NativeXRenderer reflections between", fill,
                                        {"scene_depth", "out_result", "out_spread"}, {"scene_depth"});
      if (reflect_fill_.pso) {
        SetStatic(reflect_fill_.pso, "RtReflect", reflect_constants_);
        reflect_fill_.pso->CreateShaderResourceBinding(&reflect_fill_.srb, true);
      }
    }
    reflect_.pso = CreateCompute(device_, "NativeXRenderer reflections", trace,
                                 {"rt_scene", "scene_depth", "scene_color", "out_result", "RtPositions", "RtMarks",
                                  "scene_gloss", "out_spread"},
                                 {"scene_depth", "scene_color", "scene_gloss"});
  }
  if (reflect_.pso && reflect_keep_.pso && reflect_blur_.pso && normals_.pso) {
    SetStatic(normals_.pso, "RtReflect", reflect_constants_);
    SetStatic(normals_.pso, "RtCorners", corners_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
    normals_.pso->CreateShaderResourceBinding(&normals_.srb, true);
    SetStatic(reflect_.pso, "RtSeen", seen_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    SetStatic(reflect_keep_.pso, "RtSeen", seen_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
    SetStatic(reflect_keep_.pso, "RtReflect", reflect_constants_);
    reflect_keep_.pso->CreateShaderResourceBinding(&reflect_keep_.srb, true);
    SetStatic(reflect_.pso, "RtReflect", reflect_constants_);
    SetStatic(reflect_blur_.pso, "RtReflect", reflect_constants_);
    reflect_blur_.pso->CreateShaderResourceBinding(&reflect_blur_.srb, true);
    if (reflect_blur_.srb && reflect_keep_.srb && normals_.srb) {
      reflect_.pso->CreateShaderResourceBinding(&reflect_.srb, true);
    }
  }
  auto bounce = CreateShader(device_, SHADER_TYPE_COMPUTE,
                             (rays + kBounce + kIncoming + kLast + kUnlit + kBounceMain).c_str(),
                             "NativeXRenderer bounced light", true);
  const std::string plain = std::string("#version 450\n") + kReflectCommon;
  auto bounce_blur = CreateShader(device_, SHADER_TYPE_COMPUTE, (plain + kBounceBlur).c_str(),
                                  "NativeXRenderer bounced light blur");
  auto bounce_apply = CreateShader(device_, SHADER_TYPE_COMPUTE, (plain + kBounceApply).c_str(),
                                   "NativeXRenderer bounced light on the view");
  if (reflects() && bounce && bounce_blur && bounce_apply) {
    bounce_.pso = CreateCompute(device_, "NativeXRenderer bounced light", bounce,
                                {"rt_scene", "scene_depth", "scene_color", "out_result", "RtPositions", "out_surface",
                                 "last_light", "last_surface", "known_surface"},
                                {"scene_depth", "scene_color", "last_light", "last_surface", "known_surface"});
    bounce_blur_.pso = CreateCompute(device_, "NativeXRenderer bounced light blur", bounce_blur,
                                     {"light", "surfaces", "out_result"}, {"light", "surfaces"});
    bounce_apply_.pso = CreateCompute(device_, "NativeXRenderer bounced light on the view", bounce_apply,
                                      {"light", "surfaces", "scene_depth", "scene_color", "out_result"},
                                      {"light", "surfaces", "scene_depth", "scene_color"});
    if (bounce_.pso) SetStatic(bounce_.pso, "RtSeen", seen_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    for (Pass* pass : {&bounce_blur_, &bounce_apply_, &bounce_}) {
      if (!pass->pso) break;
      SetStatic(pass->pso, "RtReflect", reflect_constants_);
      pass->pso->CreateShaderResourceBinding(&pass->srb, true);
    }
  }
  auto shadow = CreateShader(device_, SHADER_TYPE_COMPUTE,
                             (rays + kBounce + kIncoming + kLast + kUnlit + kShadow).c_str(),
                             "NativeXRenderer ray traced shadows", true);
  if (bounces() && shadow) {
    shadow_.pso = CreateCompute(device_, "NativeXRenderer ray traced shadows", shadow,
                                {"rt_scene", "scene_depth", "scene_color", "out_result", "RtPositions", "out_surface",
                                 "last_light", "last_surface"},
                                {"scene_depth", "scene_color", "last_light", "last_surface"});
    if (shadow_.pso) {
      SetStatic(shadow_.pso, "RtSeen", seen_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
      SetStatic(shadow_.pso, "RtReflect", reflect_constants_);
      shadow_.pso->CreateShaderResourceBinding(&shadow_.srb, true);
    }
  }
  if (!shades()) REXLOG_ERROR("[native_x_renderer] the ray traced shadows could not be set up: off");
  if (!bounces()) REXLOG_ERROR("[native_x_renderer] the bounced light could not be set up: off");
  if (!reflects()) {
    REXLOG_ERROR("[native_x_renderer] the floor's reflections could not be set up: off");
    return false;
  }
  REXLOG_INFO("[native_x_renderer] the floor's reflections with rays through the view's scene (D-next-17)");
  return true;
}

// The view's specular maps into gloss_, alpha 1 where a draw has one.
void RayTracing::DrawGloss(IDeviceContext* context, ITextureView* depth, uint32_t width, uint32_t height) {
  ITextureView* target = gloss_->GetDefaultView(TEXTURE_VIEW_RENDER_TARGET);
  context->SetRenderTargets(1, &target, nullptr, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  const float none[4] = {};
  context->ClearRenderTarget(target, none, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  for (const Draw& draw : built_view_->draws) {
    const Gloss& gloss = draw.gloss;
    if (!gloss.pipeline) continue;
    const uint8_t* data = built_view_->data.data() + draw.data;
    if (draw.float_size) Upload(context, gloss.pipeline->float_constants, data, draw.float_size);
    data += draw.float_size;
    for (size_t i = 0; i < constants_.size(); ++i) {
      Upload(context, constants_[i], data, sizes_[i]);
      data += sizes_[i];
    }
    GlossConstants constants{};
    std::memcpy(constants.color, gloss.color, sizeof(constants.color));
    std::memcpy(constants.depth_unpack, gloss_depth_unpack_.data(), sizeof(constants.depth_unpack));
    Upload(context, gloss_constants_, &constants, sizeof(constants));
    IShaderResourceBinding* srb = gloss.pipeline->srb;
    Set(srb, SHADER_TYPE_PIXEL, "gloss_map", gloss.map.RawPtr());
    Set(srb, SHADER_TYPE_PIXEL, "scene_depth", depth);
    context->SetPipelineState(gloss.pipeline->pso);
    context->SetViewports(1, &gloss.viewport, width, height);
    context->CommitShaderResources(srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    if (draw.index_buffer) {
      context->SetIndexBuffer(draw.index_buffer, draw.index_offset, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
      context->DrawIndexed({draw.vertex_count, draw.index_16bit ? VT_UINT16 : VT_UINT32, DRAW_FLAG_NONE});
    } else {
      context->Draw({draw.vertex_count, DRAW_FLAG_NONE});
    }
  }
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
}

// D-next-19: the light that bounces, from the view's color, into bounce_light_[0] (the view's size).
bool RayTracing::TraceBounce(IDeviceContext* context, ReflectConstants& constants, ITextureView* color,
                             ITextureView* depth, ITexture* known) {
  // The textures have the places of the finer scale, and the coarser one uses a corner of them: a change of quality
  // keeps what the last views averaged (D-next-36).
  const uint32_t most_width = (constants.size[0] + 1) / 2, most_height = (constants.size[1] + 1) / 2;
  const uint32_t width = (constants.size[0] + constants.scale - 1) / constants.scale;
  const uint32_t height = (constants.size[1] + constants.scale - 1) / constants.scale;
  constants.last_scale = std::exchange(bounce_scale_, constants.scale);
  const bool sized = bounce_history_[0] && bounce_history_[0]->GetDesc().Width == most_width &&
                     bounce_history_[0]->GetDesc().Height == most_height;
  constexpr const char* kName = "NativeXRenderer bounced light";
  for (auto* textures : {&bounce_history_, &bounce_surface_, &bounce_work_}) {
    for (auto& texture : *textures) {
      if (!ResultTexture(texture, kName, most_width, most_height, TEX_FORMAT_RGBA16_FLOAT)) return false;
    }
  }
  if (!ResultTexture(bounce_light_[0], kName, constants.size[0], constants.size[1], TEX_FORMAT_RGBA16_FLOAT)) {
    return false;
  }
  // A view skipped between (F2, a menu) leaves the last one's light behind the times.
  constants.history = sized && bounce_view_ + 1 == constants.views;
  bounce_view_ = constants.views;
  Start(context, Part::kBounce);
  bounce_turn_ ^= 1;
  auto srv = [](ITexture* texture) { return texture->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE); };
  auto run = [&](Pass& pass, ITexture* out, uint32_t across, uint32_t down) {
    Upload(context, reflect_constants_, &constants, sizeof(constants));
    Set(pass.srb, SHADER_TYPE_COMPUTE, "out_result", out->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
    context->SetPipelineState(pass.pso);
    context->CommitShaderResources(pass.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    context->DispatchCompute(DispatchComputeAttribs((across + 7) / 8, (down + 7) / 8, 1));
  };
  ITexture* light = bounce_history_[bounce_turn_];
  ITexture* surface = bounce_surface_[bounce_turn_];
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "rt_scene", tlas_);
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "scene_color", color);
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "out_surface", surface->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "last_light", srv(bounce_history_[bounce_turn_ ^ 1]));
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "last_surface", srv(bounce_surface_[bounce_turn_ ^ 1]));
  constants.step = known ? 1 : 0;
  Set(bounce_.srb, SHADER_TYPE_COMPUTE, "known_surface",
      srv(known ? known : bounce_surface_[bounce_turn_ ^ 1].RawPtr()));
  run(bounce_, light, (width + 1) / 2, height);
  Set(bounce_blur_.srb, SHADER_TYPE_COMPUTE, "surfaces", srv(surface));
  for (uint32_t pass = 0; pass < 3; ++pass) {
    constants.step = 1u << pass;
    Set(bounce_blur_.srb, SHADER_TYPE_COMPUTE, "light", srv(pass ? bounce_work_[1 - pass % 2].RawPtr() : light));
    run(bounce_blur_, bounce_work_[pass % 2], width, height);
  }
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "light", srv(bounce_work_[0]));
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "surfaces", srv(surface));
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "scene_color", color);
  run(bounce_apply_, bounce_light_[0], constants.size[0], constants.size[1]);
  return true;
}

// D-next-20: the shadows from above, into shadow_view_ (the view's size): what its color is multiplied by.
bool RayTracing::TraceShadows(IDeviceContext* context, ReflectConstants& constants, ITextureView* color,
                              ITextureView* depth) {
  const uint32_t most_width = (constants.size[0] + 1) / 2, most_height = (constants.size[1] + 1) / 2;
  const uint32_t width = (constants.size[0] + constants.scale - 1) / constants.scale;
  const uint32_t height = (constants.size[1] + constants.scale - 1) / constants.scale;
  constants.last_scale = std::exchange(shadow_scale_, constants.scale);
  const bool sized = shadow_history_[0] && shadow_history_[0]->GetDesc().Width == most_width &&
                     shadow_history_[0]->GetDesc().Height == most_height;
  constexpr const char* kName = "NativeXRenderer ray traced shadows";
  for (auto* textures : {&shadow_history_, &shadow_surface_, &shadow_work_}) {
    for (auto& texture : *textures) {
      if (!ResultTexture(texture, kName, most_width, most_height, TEX_FORMAT_RGBA16_FLOAT)) return false;
    }
  }
  if (!ResultTexture(shadow_view_, kName, constants.size[0], constants.size[1], TEX_FORMAT_RGBA16_FLOAT)) return false;
  constants.history = sized && shadow_last_ + 1 == constants.views;
  shadow_last_ = constants.views;
  Start(context, Part::kShadows);
  shadow_turn_ ^= 1;
  auto srv = [](ITexture* texture) { return texture->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE); };
  auto run = [&](Pass& pass, ITexture* out, uint32_t across, uint32_t down) {
    Upload(context, reflect_constants_, &constants, sizeof(constants));
    Set(pass.srb, SHADER_TYPE_COMPUTE, "out_result", out->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
    context->SetPipelineState(pass.pso);
    context->CommitShaderResources(pass.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    context->DispatchCompute(DispatchComputeAttribs((across + 7) / 8, (down + 7) / 8, 1));
  };
  ITexture* shade = shadow_history_[shadow_turn_];
  ITexture* surface = shadow_surface_[shadow_turn_];
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "rt_scene", tlas_);
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "scene_color", color);
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "out_surface", surface->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "last_light", srv(shadow_history_[shadow_turn_ ^ 1]));
  Set(shadow_.srb, SHADER_TYPE_COMPUTE, "last_surface", srv(shadow_surface_[shadow_turn_ ^ 1]));
  run(shadow_, shade, (width + 1) / 2, height);
  Set(bounce_blur_.srb, SHADER_TYPE_COMPUTE, "surfaces", srv(surface));
  for (uint32_t pass = 0; pass < 2; ++pass) {
    constants.step = 1u << pass;
    Set(bounce_blur_.srb, SHADER_TYPE_COMPUTE, "light", srv(pass ? shadow_work_[0].RawPtr() : shade));
    run(bounce_blur_, shadow_work_[pass], width, height);
  }
  constants.step = 0;
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "light", srv(shadow_work_[1]));
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "surfaces", srv(surface));
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
  Set(bounce_apply_.srb, SHADER_TYPE_COMPUTE, "scene_color", color);
  run(bounce_apply_, shadow_view_, constants.size[0], constants.size[1]);
  constants.step = 1;
  return true;
}

void RayTracing::DrawReflections(IDeviceContext* context, ITextureView* color, ITextureView* color_srv,
                                 ITextureView* depth, const AmbientOcclusion::Camera& camera, float z_min,
                                 float z_max, const Matrix& world, float strength, float bounce,
                                 float shadows, RayQuality quality) {
  if (!built_triangles_ || !reflects() || !color || !color_srv || !depth) return;
  const TEXTURE_FORMAT format = color->GetDesc().Format;
  Pass* composite = CompositePass(format, debug_reflections() ? Blend::kReplace : Blend::kAdd);
  Pass* darken = CompositePass(format, debug_reflections() ? Blend::kReplace : Blend::kMultiply);
  if (!composite || !darken) return;
  const TextureDesc& target = color->GetTexture()->GetDesc();
  for (auto& texture : reflections_) {
    if (!ResultTexture(texture, "NativeXRenderer reflections", target.Width, target.Height, TEX_FORMAT_RGBA16_FLOAT)) {
      return;
    }
  }
  if (!ResultTexture(gloss_, "NativeXRenderer reflections specular maps", target.Width, target.Height,
                     TEX_FORMAT_RGBA8_UNORM) ||
      !ResultTexture(spread_, "NativeXRenderer reflections spread", target.Width, target.Height,
                     TEX_FORMAT_R16_FLOAT)) {
    return;
  }
  ReflectConstants constants{};
  constants.ray[0] = camera.tan_half_fov_x;
  constants.ray[1] = camera.tan_half_fov_y;
  constants.ray[2] = camera.near_plane;
  constants.ray[3] = std::min(camera.far_plane, 1e6f);
  constants.depth_unpack[0] = camera.linearize_mul;
  constants.depth_unpack[1] = camera.linearize_add;
  constants.depth_unpack[2] = z_min;
  constants.depth_unpack[3] = z_max != z_min ? 1.0f / (z_max - z_min) : 1.0f;
  std::memcpy(constants.world, world.data(), sizeof(constants.world));
  std::copy(std::begin(constants.depth_unpack), std::end(constants.depth_unpack), gloss_depth_unpack_.begin());
  constants.strength = strength;
  constants.views = ++reflect_views_;
  constants.size[0] = target.Width;
  constants.size[1] = target.Height;
  constants.debug = debug_ == Debug::kReflections ? 1 : debug_ == Debug::kBounce ? 2 : 0;
  constants.bounce = bounce;
  constants.shadows = shadows;
  constants.sparse = quality == RayQuality::kUltra || !reflect_fill_.srb ? 0 : quality == RayQuality::kLow ? 2 : 1;
  constants.scale = quality >= RayQuality::kMedium ? 4 : 2;
  std::memcpy(constants.last_world, last_world_.data(), sizeof(constants.last_world));
  std::memcpy(constants.last_ray, last_ray_.data(), sizeof(constants.last_ray));
  std::memcpy(last_world_.data(), constants.world, sizeof(constants.world));
  std::memcpy(last_ray_.data(), constants.ray, sizeof(constants.ray));
  constants.triangles = built_triangles_;
  context->SetRenderTargets(0, nullptr, nullptr, RESOURCE_STATE_TRANSITION_MODE_NONE);
  Upload(context, reflect_constants_, &constants, sizeof(constants));
  auto run = [&](Pass& pass, ITexture* out, uint32_t divide = 1, uint32_t divide_down = 1) {
    Set(pass.srb, SHADER_TYPE_COMPUTE, "out_result", out->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
    context->SetPipelineState(pass.pso);
    context->CommitShaderResources(pass.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    const uint32_t across = (target.Width + divide - 1) / divide;
    const uint32_t down = (target.Height + divide_down - 1) / divide_down;
    context->DispatchCompute(DispatchComputeAttribs((across + 7) / 8, (down + 7) / 8, 1));
  };
  for (Pass* pass : {&reflect_keep_, &reflect_}) {
    Set(pass->srb, SHADER_TYPE_COMPUTE, "rt_scene", tlas_);
    Set(pass->srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
    Set(pass->srb, SHADER_TYPE_COMPUTE, "scene_color", color_srv);
  }
  Start(context, Part::kSeen);
  context->SetPipelineState(reflect_keep_.pso);
  context->CommitShaderResources(reflect_keep_.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  context->DispatchCompute(DispatchComputeAttribs((target.Width + 31) / 32, (target.Height + 31) / 32, 1));
  // All from the view as the game drew it: none sees the others.
  const bool shaded = shadows > 0.0f && shades() && TraceShadows(context, constants, color_srv, depth);
  const bool lit = bounce > 0.0f && bounces() &&
                   TraceBounce(context, constants, color_srv, depth,
                               shaded ? shadow_surface_[shadow_turn_].RawPtr() : nullptr);
  // Before what they add: a light that comes from another side is not in the shadow of the ones above.
  if (shaded && (!debug_reflections() || debug_ == Debug::kShadows)) {
    Composite(context, *darken, color, shadow_view_->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  }
  constants.step = 1;
  if (strength > 0.0f && (!debug_reflections() || debug_ == Debug::kReflections)) {
    Start(context, Part::kMaterials);
    DrawGloss(context, depth, target.Width, target.Height);
    Set(normals_.srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    Set(normals_.srb, SHADER_TYPE_COMPUTE, "RtMarks", marks_->GetDefaultView(BUFFER_VIEW_UNORDERED_ACCESS));
    context->SetPipelineState(normals_.pso);
    for (uint32_t step = 0; step < 3; ++step) {
      constants.step = step;
      Upload(context, reflect_constants_, &constants, sizeof(constants));
      // The transition is the barrier between the steps: each reads what the one before wrote.
      context->CommitShaderResources(normals_.srb, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
      context->DispatchCompute(DispatchComputeAttribs(((step ? built_triangles_ : kCornerCells) + 127) / 128, 1, 1));
    }
    constants.step = 1;
    Upload(context, reflect_constants_, &constants, sizeof(constants));
    Set(reflect_.srb, SHADER_TYPE_COMPUTE, "RtPositions", positions_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    Set(reflect_.srb, SHADER_TYPE_COMPUTE, "RtMarks", marks_->GetDefaultView(BUFFER_VIEW_SHADER_RESOURCE));
    Set(reflect_.srb, SHADER_TYPE_COMPUTE, "scene_gloss", gloss_->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
    Set(reflect_.srb, SHADER_TYPE_COMPUTE, "out_spread", spread_->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
    Start(context, Part::kReflections);
    run(reflect_, reflections_[0], constants.sparse ? 2 : 1, constants.sparse == 2 ? 2 : 1);
    if (constants.sparse) {
      Set(reflect_fill_.srb, SHADER_TYPE_COMPUTE, "scene_depth", depth);
      Set(reflect_fill_.srb, SHADER_TYPE_COMPUTE, "out_spread", spread_->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS));
      run(reflect_fill_, reflections_[0], constants.sparse == 1 ? 2 : 1);
    }
    Start(context, Part::kFilter);
    Set(reflect_blur_.srb, SHADER_TYPE_COMPUTE, "spreads", spread_->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
    for (uint32_t pass = 0; pass < 2; ++pass) {
      constants.step = pass + 1;
      Upload(context, reflect_constants_, &constants, sizeof(constants));
      Set(reflect_blur_.srb, SHADER_TYPE_COMPUTE, "reflection",
          reflections_[pass % 2]->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
      run(reflect_blur_, reflections_[1 - pass % 2]);
    }
    Composite(context, *composite, color, reflections_[0]->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  }
  if (lit && (!debug_reflections() || debug_ == Debug::kBounce)) {
    Composite(context, *composite, color, bounce_light_[0]->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE));
  }
}

void RayTracing::ReadCounters(IDeviceContext* context) {
  IBuffer* readback = readbacks_[traces_ % kReadbacks];
  if (traces_ >= kReadbacks) {
    void* mapped = nullptr;
    context->MapBuffer(readback, MAP_READ, MAP_FLAG_DO_NOT_WAIT, mapped);
    if (mapped) {
      const auto* values = static_cast<const uint32_t*>(mapped);
      for (uint32_t i = 0; i < kCounters; ++i) {
        pixels_[i].fetch_add(values[i] - last_counters_[i], std::memory_order_relaxed);
        last_counters_[i] = values[i];
      }
      context->UnmapBuffer(readback, MAP_READ);
    }
  }
  context->CopyBuffer(counters_, 0, RESOURCE_STATE_TRANSITION_MODE_TRANSITION, readback, 0, kCounters * 4,
                      RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
  ++traces_;
}

std::string RayTracing::TakeStats() {
  std::array<uint64_t, kCounters> pixels;
  for (uint32_t i = 0; i < kCounters; ++i) pixels[i] = pixels_[i].exchange(0, std::memory_order_relaxed);
  const double views = std::max(1.0, double(views_));
  const double surface = std::max(1.0, double(pixels[0])), background = std::max(1.0, double(pixels[5]));
  std::string text = std::format(
      "{} views, {:.0f} draws and {:.0f} triangles each; of the pixels with a surface {:.2f} % hit at its depth, "
      "{:.2f} % nearer, {:.2f} % farther, {:.2f} % missed; of the background's {:.2f} % hit; depth-writing draws left "
      "out a view: {:.1f} not triangles, {:.1f} that sample textures for their vertices, {:.1f} cut out "
      "by their alpha, {:.1f} without constants, {:.1f} whose shader is not ready or not possible, {:.1f} with "
      "the scene full",
      views_, double(draws_) / views, double(triangles_) / views, 100.0 * double(pixels[1]) / surface,
      100.0 * double(pixels[2]) / surface, 100.0 * double(pixels[3]) / surface, 100.0 * double(pixels[4]) / surface,
      100.0 * double(pixels[6]) / background, skipped_[kSkipPrimitive] / views,
      skipped_[kSkipTextures] / views, skipped_[kSkipCutout] / views, skipped_[kSkipCamera] / views,
      skipped_[kSkipShader] / views,
      skipped_[kSkipFull] / views);
  views_ = draws_ = triangles_ = 0;
  skipped_ = {};
  return text;
}

}  // namespace native_x_renderer

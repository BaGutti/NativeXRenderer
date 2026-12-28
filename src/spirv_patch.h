// NativeXRenderer - small fix-ups to SPIR-V modules before DiligentCore reflects them (internal, D18).
//
// DiligentCore refuses a module without OpSource and binds resources by name. The SDK's translator emits
// names but no OpSource; the SDK's precompiled utility shaders (texture loading) are stripped of both.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace native_x_renderer::spirv {

// A resource to name: the variable decorated with this descriptor set and binding, or, with
// push_constants, the push constant block. The variable and its block type get the name (DiligentCore
// names buffers by their block type).
struct ResourceName {
  uint32_t set = 0, binding = 0;
  bool push_constants = false;
  std::string name;
};

// Returns the module with "OpSource Unknown 0" (if it has no OpSource) and OpName instructions for the
// resources listed, in the debug section.
std::vector<uint32_t> PrepareForDiligent(const uint32_t* words, size_t word_count,
                                         const std::vector<ResourceName>& names = {});

// The translator's textures and samplers of descriptor set `set` named by their place, for the game pipelines'
// one resource signature (D131): the image at binding b becomes "<prefix>t<b>", the sampler at binding T + j (the
// translator puts its samplers after its T images) "<prefix>s<j>"; each variable's own name is replaced. False, and
// the module unchanged, when the set holds more than `max_textures` images or `max_samplers` samplers, or bindings
// out of that order.
bool NamePositionally(std::vector<uint32_t>& module, uint32_t set, const std::string& prefix, uint32_t max_textures,
                      uint32_t max_samplers);

// The motion vertex shader of a translated guest vertex shader (D48): the same shader run twice, first
// with the last frame's float constants (a second uniform block, XeFloatConstantsPrevious, variable
// xe_uniform_float_constants_previous, in the float constants' descriptor set), then with this frame's.
// Its position output is this frame's; the two positions in clip space are also written to the vec4
// outputs at `previous_location` and `current_location`. Each load of a float constant becomes a select
// between the two blocks on a private flag, which the entry point sets around the two calls (the driver
// inlines them and folds the flag: each call reads one block).
// Returns an empty vector for a module this cannot patch: SPIR-V before 1.4 (a select with a scalar
// condition on vectors), no xe_uniform_float_constants, no position output, those locations in use, or a
// float constant pointer used other than by OpLoad.
std::vector<uint32_t> MakeMotionVertexShader(const uint32_t* words, size_t word_count, uint32_t previous_location,
                                             uint32_t current_location);

// The vertex shader of a translated guest vertex shader as a compute shader that keeps positions (D-next-15): its
// inputs and outputs become private variables, and one invocation runs it for one vertex. Resources of its own, in a
// descriptor set after the module's: the storage buffers RtIndices (uint[], gl_VertexIndex of each vertex) and
// RtPositions (vec4[]), and the uniform block RtDraw { uint first, last; vec4 clip_scale, w_scale; } (std140).
// Invocation i, for the vertices from `first` to `last`: RtPositions[first + i] = clip * clip_scale + clip.wwww *
// w_scale. Returns an empty vector for a module this cannot patch.
std::vector<uint32_t> MakePositionComputeShader(const uint32_t* words, size_t word_count);

// The fragment shader of a translated guest pixel shader with each color written to a target (outputs at locations 0 to
// 3) held between the bounds the system constants have for it (edram_rt_clamp: low color, low alpha, high color, high
// alpha, which the translator only uses without host render targets), as a fixed-point target does before it blends
// (D-next-31). Returns an empty vector for a module this cannot patch, or that writes no color.
std::vector<uint32_t> ClampColorOutputs(const uint32_t* words, size_t word_count);

// D146: the 32-bit words of the uniform block whose variable is named `variable` that the module loads (OpLoad of a
// 32-bit scalar or vector through access chains with constant indices) and that lie whole within one of
// `byte_ranges` ([first, end) byte offsets in the block): their dword indices, sorted, each once. Empty if there are
// none, or the module has no such variable.
std::vector<uint32_t> FindUniformWords(const uint32_t* words, size_t word_count, const std::string& variable,
                                       const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges);
// The module with those loads made constants: the word at dword index `indices[i]` (as FindUniformWords returned
// them) is `values[i]`. Each load keeps its result id: an OpCopyObject or OpBitcast of a new constant. Loads of words
// not in `indices` stay. Empty if nothing could be made constant.
std::vector<uint32_t> SpecializeUniformWords(const uint32_t* words, size_t word_count, const std::string& variable,
                                             const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges,
                                             const std::vector<uint32_t>& indices, const uint32_t* values);

}  // namespace native_x_renderer::spirv

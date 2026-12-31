// NativeXRenderer - see spirv_patch.h.

#include "spirv_patch.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <array>
#include <initializer_list>
#include <string>
#include <unordered_map>

namespace native_x_renderer::spirv {

namespace {

constexpr uint32_t kHeaderWords = 5;

// Opcodes and operands used here (SPIR-V 1.0 specification).
constexpr uint32_t kOpSource = 3, kOpName = 5, kOpExtension = 10, kOpExtInstImport = 11, kOpMemoryModel = 14,
                   kOpEntryPoint = 15, kOpExecutionMode = 16, kOpCapability = 17, kOpTypePointer = 32,
                   kOpVariable = 59, kOpDecorate = 71, kOpExecutionModeId = 331;
constexpr uint32_t kDecorationBinding = 33, kDecorationDescriptorSet = 34;
constexpr uint32_t kStorageClassPushConstant = 9;

void AppendName(std::vector<uint32_t>& out, uint32_t id, const std::string& name) {
  // The literal string is nul-terminated and padded to whole words.
  uint32_t string_words = uint32_t(name.size() / 4 + 1);
  out.push_back(((2 + string_words) << 16) | kOpName);
  out.push_back(id);
  size_t first = out.size();
  out.resize(first + string_words, 0);
  for (size_t i = 0; i < name.size(); ++i) {
    out[first + i / 4] |= uint32_t(uint8_t(name[i])) << (8 * (i % 4));
  }
}

}  // namespace

std::vector<uint32_t> PrepareForDiligent(const uint32_t* words, size_t word_count,
                                         const std::vector<ResourceName>& names) {
  std::vector<uint32_t> module(words, words + word_count);
  if (word_count < kHeaderWords) return module;

  // One pass: where debug instructions go, whether there is an OpSource, and what to name.
  size_t debug_position = 0;
  bool has_source = false;
  std::unordered_map<uint32_t, uint32_t> sets, bindings;  // variable id -> decoration
  std::unordered_map<uint32_t, uint32_t> pointee;         // pointer type id -> pointee type id
  struct Variable {
    uint32_t id, pointer_type, storage_class;
  };
  std::vector<Variable> variables;
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    if (!count || i + count > word_count) break;
    const uint32_t* op = words + i + 1;
    bool preamble = opcode == kOpCapability || opcode == kOpExtension || opcode == kOpExtInstImport ||
                    opcode == kOpMemoryModel || opcode == kOpEntryPoint || opcode == kOpExecutionMode ||
                    opcode == kOpExecutionModeId;
    if (!preamble && !debug_position) debug_position = i;
    if (opcode == kOpSource) has_source = true;
    if (opcode == kOpDecorate && count >= 4) {
      if (op[1] == kDecorationDescriptorSet) sets[op[0]] = op[2];
      if (op[1] == kDecorationBinding) bindings[op[0]] = op[2];
    }
    if (opcode == kOpTypePointer && count >= 4) pointee[op[0]] = op[2];
    if (opcode == kOpVariable && count >= 4) variables.push_back({op[1], op[0], op[2]});
    i += count;
  }
  if (!debug_position) debug_position = word_count;

  std::vector<uint32_t> inserted;
  if (!has_source) {
    inserted.insert(inserted.end(), {(3u << 16) | kOpSource, 0 /* SourceLanguageUnknown */, 0 /* version */});
  }
  for (const ResourceName& resource : names) {
    for (const Variable& variable : variables) {
      bool match;
      if (resource.push_constants) {
        match = variable.storage_class == kStorageClassPushConstant;
      } else {
        auto set = sets.find(variable.id);
        auto binding = bindings.find(variable.id);
        match = set != sets.end() && binding != bindings.end() && set->second == resource.set &&
                binding->second == resource.binding;
      }
      if (!match) continue;
      AppendName(inserted, variable.id, resource.name);
      auto type = pointee.find(variable.pointer_type);
      if (type != pointee.end()) AppendName(inserted, type->second, resource.name);
    }
  }
  // Debug instructions come in three groups: OpString/OpSource..., then OpName/OpMemberName, then
  // OpModuleProcessed. Inserting before the first non-preamble instruction keeps that order for the two
  // kinds of modules here: the translator's (names, no OpSource; only OpSource is added) and the stripped
  // utility shaders (no debug instructions at all).
  module.insert(module.begin() + debug_position, inserted.begin(), inserted.end());
  return module;
}

bool NamePositionally(std::vector<uint32_t>& module, uint32_t set, const std::string& prefix, uint32_t max_textures,
                      uint32_t max_samplers) {
  constexpr uint32_t kOpTypeImage = 25, kOpTypeSampler = 26;
  const size_t word_count = module.size();
  if (word_count < kHeaderWords) return false;
  std::unordered_map<uint32_t, uint32_t> sets, bindings, pointee, kinds;  // kinds: type id -> opcode
  std::unordered_map<uint32_t, size_t> name_at;                          // id -> its OpName's word
  std::vector<std::pair<uint32_t, uint32_t>> variables;                   // id, pointer type
  size_t first_name = 0;
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = module[i] & 0xFFFF, count = module[i] >> 16;
    if (!count || i + count > word_count) return false;
    const uint32_t* op = module.data() + i + 1;
    if (opcode == kOpName && count >= 3) {
      name_at[op[0]] = i;
      if (!first_name) first_name = i;
    }
    if (opcode == kOpDecorate && count >= 4) {
      if (op[1] == kDecorationDescriptorSet) sets[op[0]] = op[2];
      if (op[1] == kDecorationBinding) bindings[op[0]] = op[2];
    }
    if (opcode == kOpTypePointer && count >= 4) pointee[op[0]] = op[2];
    if ((opcode == kOpTypeImage || opcode == kOpTypeSampler) && count >= 2) kinds[op[0]] = opcode;
    if (opcode == kOpVariable && count >= 4) variables.push_back({op[1], op[0]});
    i += count;
  }
  struct Resource {
    uint32_t id, binding;
    bool image;
  };
  std::vector<Resource> resources;
  uint32_t images = 0;
  for (const auto& [id, pointer] : variables) {
    auto s = sets.find(id);
    auto b = bindings.find(id);
    auto type = pointee.find(pointer);
    if (s == sets.end() || s->second != set || b == bindings.end() || type == pointee.end()) continue;
    auto kind = kinds.find(type->second);
    if (kind == kinds.end()) return false;  // something else in that set: left as it is
    bool image = kind->second == kOpTypeImage;
    resources.push_back({id, b->second, image});
    images += image;
  }
  uint32_t samplers = uint32_t(resources.size()) - images;
  if (images > max_textures || samplers > max_samplers) return false;
  for (const Resource& r : resources) {
    if (r.image ? r.binding >= images : (r.binding < images || r.binding - images >= samplers)) return false;
  }
  // Every variable's OpName replaced where it is (the translator names them all), or added before the first name.
  std::vector<uint32_t> out;
  out.reserve(word_count + resources.size() * 4);
  std::unordered_map<size_t, std::string> replace;  // OpName word -> new name
  std::vector<uint32_t> added;
  for (const Resource& r : resources) {
    std::string name = prefix + (r.image ? "t" + std::to_string(r.binding) : "s" + std::to_string(r.binding - images));
    auto at = name_at.find(r.id);
    if (at != name_at.end()) {
      replace[at->second] = name;
    } else {
      AppendName(added, r.id, name);
    }
  }
  for (size_t i = 0; i < word_count;) {
    if (i < kHeaderWords) {
      out.push_back(module[i++]);
      continue;
    }
    uint32_t count = module[i] >> 16;
    if (i == first_name) out.insert(out.end(), added.begin(), added.end());
    auto r = replace.find(i);
    if (r != replace.end()) {
      AppendName(out, module[i + 1], r->second);
    } else {
      out.insert(out.end(), module.begin() + i, module.begin() + i + count);
    }
    i += count;
  }
  if (!first_name) return false;  // no debug names at all: not the translator's module
  module = std::move(out);
  return true;
}

namespace {

// More of the specification, for the motion vertex shader.
constexpr uint32_t kOpSourceContinued = 2, kOpSourceExtension = 4, kOpMemberName = 6, kOpString = 7,
                   kOpTypeVoid = 19, kOpTypeBool = 20, kOpTypeInt = 21, kOpTypeFloat = 22, kOpTypeVector = 23,
                   kOpTypeStruct = 30, kOpConstantTrue = 41, kOpConstantFalse = 42, kOpConstant = 43,
                   kOpFunction = 54, kOpFunctionEnd = 56, kOpFunctionCall = 57, kOpLoad = 61, kOpStore = 62,
                   kOpAccessChain = 65, kOpInBoundsAccessChain = 66, kOpMemberDecorate = 72, kOpDecorationGroup = 73,
                   kOpGroupDecorate = 74, kOpGroupMemberDecorate = 75, kOpSelect = 169, kOpLabel = 248,
                   kOpReturn = 253, kOpModuleProcessed = 330, kOpDecorateId = 332, kOpDecorateString = 5632,
                   kOpMemberDecorateString = 5633;
constexpr uint32_t kDecorationBlock = 2, kDecorationBuiltIn = 11, kDecorationLocation = 30, kDecorationOffset = 35;
constexpr uint32_t kBuiltInPosition = 0;
constexpr uint32_t kStorageClassUniform = 2, kStorageClassOutput = 3, kStorageClassPrivate = 6;

void Append(std::vector<uint32_t>& out, uint32_t opcode, std::initializer_list<uint32_t> operands) {
  out.push_back((uint32_t(operands.size() + 1) << 16) | opcode);
  out.insert(out.end(), operands);
}

// A literal string operand, up to its nul.
std::string ReadString(const uint32_t* operand, size_t words) {
  std::string string;
  for (size_t i = 0; i < words * 4; ++i) {
    char c = char((operand[i / 4] >> (8 * (i % 4))) & 0xFF);
    if (!c) break;
    string += c;
  }
  return string;
}

}  // namespace

std::vector<uint32_t> MakeMotionVertexShader(const uint32_t* words, size_t word_count, uint32_t previous_location,
                                             uint32_t current_location) {
  if (word_count < kHeaderWords || words[1] < 0x00010400) return {};
  uint32_t bound = words[3];

  // What the patch needs, in one pass.
  uint32_t float_constants = 0, main_function = 0, main_type = 0;
  uint32_t type_void = 0, type_bool = 0, type_float = 0, type_vec4 = 0, type_int = 0;
  uint32_t position_struct = 0, position_member = 0;
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> pointers;  // pointer type -> storage class, pointee
  std::unordered_map<uint32_t, uint32_t> variables;                      // variable -> pointer type
  std::unordered_map<uint32_t, std::vector<uint32_t>> structs;           // struct type -> member types
  std::unordered_map<uint32_t, uint32_t> sets, bindings, locations;      // variable -> decoration
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    if (!count || i + count > word_count) return {};
    const uint32_t* op = words + i + 1;
    switch (opcode) {
      case kOpName:
        if (count >= 3 && ReadString(op + 1, count - 2) == "xe_uniform_float_constants") float_constants = op[0];
        break;
      case kOpEntryPoint:
        if (count >= 3) main_function = op[1];
        break;
      case kOpTypeVoid: type_void = op[0]; break;
      case kOpTypeBool: type_bool = op[0]; break;
      case kOpTypeFloat:
        if (op[1] == 32) type_float = op[0];
        break;
      case kOpTypeInt:
        if (op[1] == 32 && !type_int) type_int = op[0];
        break;
      case kOpTypeVector:
        if (type_float && op[1] == type_float && op[2] == 4) type_vec4 = op[0];
        break;
      case kOpTypeStruct: structs[op[0]].assign(op + 1, op + count - 1); break;
      case kOpTypePointer:
        if (count >= 4) pointers[op[0]] = {op[1], op[2]};
        break;
      case kOpVariable:
        if (count >= 4) variables[op[1]] = op[0];
        break;
      case kOpDecorate:
        if (count >= 4 && op[1] == kDecorationDescriptorSet) sets[op[0]] = op[2];
        if (count >= 4 && op[1] == kDecorationBinding) bindings[op[0]] = op[2];
        if (count >= 4 && op[1] == kDecorationLocation) locations[op[0]] = op[2];
        break;
      case kOpMemberDecorate:
        if (count >= 5 && op[2] == kDecorationBuiltIn && op[3] == kBuiltInPosition) {
          position_struct = op[0];
          position_member = op[1];
        }
        break;
      case kOpFunction:
        if (count >= 5 && op[1] == main_function) main_type = op[3];
        break;
      default: break;
    }
    i += count;
  }
  auto pointee = [&](uint32_t variable, uint32_t storage_class) -> uint32_t {
    auto type = variables.find(variable);
    if (type == variables.end()) return 0;
    auto pointer = pointers.find(type->second);
    return pointer != pointers.end() && pointer->second.first == storage_class ? pointer->second.second : 0;
  };
  uint32_t float_constants_struct = pointee(float_constants, kStorageClassUniform);
  auto float_constants_members = structs.find(float_constants_struct);
  uint32_t position_variable = 0;
  for (const auto& [variable, type] : variables) {
    uint32_t output = pointee(variable, kStorageClassOutput);
    if (position_struct && output == position_struct) position_variable = variable;
    auto location = locations.find(variable);
    if (output && location != locations.end() &&
        (location->second == previous_location || location->second == current_location)) {
      return {};
    }
  }
  if (!float_constants_struct || float_constants_members == structs.end() ||
      float_constants_members->second.size() != 1 || !sets.count(float_constants) || !position_variable ||
      !main_function || !main_type || !type_void || !type_bool || !type_vec4 || !type_int) {
    return {};
  }
  // A binding of its own in the float constants' set (DiligentCore assigns its own when it creates the
  // pipeline; the module's only has to be unique).
  uint32_t set = sets[float_constants], binding = 0;
  for (const auto& [variable, variable_set] : sets) {
    auto variable_binding = bindings.find(variable);
    if (variable_set == set && variable_binding != bindings.end()) {
      binding = std::max(binding, variable_binding->second + 1);
    }
  }

  uint32_t struct_previous = bound++, pointer_previous = bound++, variable_previous = bound++;
  uint32_t pointer_bool = bound++, constant_true = bound++, constant_false = bound++, flag = bound++;
  uint32_t pointer_output = bound++, output_previous = bound++, output_current = bound++, constant_member = bound++;
  uint32_t new_main = bound++;

  // The module again, by section (SPIR-V specification, 2.4), with the loads of float constants turned
  // into selects.
  std::vector<uint32_t> preamble, debug, processed, annotations, globals, functions;
  // A pointer into the float constants -> the same pointer into the previous block.
  std::unordered_map<uint32_t, uint32_t> previous_chains;
  bool in_functions = false;
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    const uint32_t* instruction = words + i;
    const uint32_t* op = instruction + 1;
    i += count;
    if (opcode == kOpFunction) in_functions = true;
    if (in_functions) {
      if ((opcode == kOpAccessChain || opcode == kOpInBoundsAccessChain) && count >= 4 && op[2] == float_constants) {
        uint32_t previous = bound++;
        functions.insert(functions.end(), instruction, instruction + count);
        functions.insert(functions.end(), instruction, instruction + count);
        functions[functions.size() - count + 2] = previous;
        functions[functions.size() - count + 3] = variable_previous;
        previous_chains[op[1]] = previous;
        continue;
      }
      if (opcode == kOpLoad && count >= 4 && previous_chains.count(op[2])) {
        uint32_t current = bound++, previous = bound++, use_previous = bound++;
        functions.push_back(instruction[0]);
        functions.insert(functions.end(), {op[0], current, op[2]});
        functions.insert(functions.end(), op + 3, op + count - 1);  // memory operands
        functions.push_back(instruction[0]);
        functions.insert(functions.end(), {op[0], previous, previous_chains[op[2]]});
        functions.insert(functions.end(), op + 3, op + count - 1);
        Append(functions, kOpLoad, {type_bool, use_previous, flag});
        Append(functions, kOpSelect, {op[0], op[1], use_previous, previous, current});
        continue;
      }
      // Any other use of the float constants or of a pointer into them (or a literal operand with the
      // same value): the shader gets no motion, which is safe.
      for (uint32_t k = 0; k + 1 < count; ++k) {
        if (op[k] == float_constants || previous_chains.count(op[k])) return {};
      }
      functions.insert(functions.end(), instruction, instruction + count);
      continue;
    }
    switch (opcode) {
      case kOpCapability: case kOpExtension: case kOpExtInstImport: case kOpMemoryModel:
        preamble.insert(preamble.end(), instruction, instruction + count);
        break;
      case kOpEntryPoint: {
        // The new entry point, with the new variables in its interface (since SPIR-V 1.4, every global
        // variable it uses).
        size_t start = preamble.size();
        preamble.insert(preamble.end(), instruction, instruction + count);
        preamble[start + 2] = new_main;
        preamble.insert(preamble.end(), {variable_previous, flag, output_previous, output_current});
        preamble[start] = (uint32_t(preamble.size() - start) << 16) | kOpEntryPoint;
        break;
      }
      case kOpExecutionMode: case kOpExecutionModeId: {
        size_t start = preamble.size();
        preamble.insert(preamble.end(), instruction, instruction + count);
        if (preamble[start + 1] == main_function) preamble[start + 1] = new_main;
        break;
      }
      case kOpSourceContinued: case kOpSource: case kOpSourceExtension: case kOpName: case kOpMemberName:
      case kOpString:
        debug.insert(debug.end(), instruction, instruction + count);
        break;
      case kOpModuleProcessed:
        processed.insert(processed.end(), instruction, instruction + count);
        break;
      case kOpDecorate: case kOpMemberDecorate: case kOpDecorationGroup: case kOpGroupDecorate:
      case kOpGroupMemberDecorate: case kOpDecorateId: case kOpDecorateString: case kOpMemberDecorateString:
        annotations.insert(annotations.end(), instruction, instruction + count);
        break;
      default:
        globals.insert(globals.end(), instruction, instruction + count);
        break;
    }
  }
  if (previous_chains.empty()) return {};

  // The previous block: the layout of XeFloatConstants (its array type, with its stride, is shared).
  AppendName(debug, struct_previous, "XeFloatConstantsPrevious");
  AppendName(debug, variable_previous, "xe_uniform_float_constants_previous");
  AppendName(debug, output_previous, "xe_out_motion_previous");
  AppendName(debug, output_current, "xe_out_motion_current");
  Append(annotations, kOpDecorate, {struct_previous, kDecorationBlock});
  Append(annotations, kOpMemberDecorate, {struct_previous, 0, kDecorationOffset, 0});
  Append(annotations, kOpDecorate, {variable_previous, kDecorationDescriptorSet, set});
  Append(annotations, kOpDecorate, {variable_previous, kDecorationBinding, binding});
  Append(annotations, kOpDecorate, {output_previous, kDecorationLocation, previous_location});
  Append(annotations, kOpDecorate, {output_current, kDecorationLocation, current_location});
  Append(globals, kOpTypeStruct, {struct_previous, float_constants_members->second[0]});
  Append(globals, kOpTypePointer, {pointer_previous, kStorageClassUniform, struct_previous});
  Append(globals, kOpVariable, {pointer_previous, variable_previous, kStorageClassUniform});
  Append(globals, kOpTypePointer, {pointer_bool, kStorageClassPrivate, type_bool});
  Append(globals, kOpConstantTrue, {type_bool, constant_true});
  Append(globals, kOpConstantFalse, {type_bool, constant_false});
  Append(globals, kOpVariable, {pointer_bool, flag, kStorageClassPrivate, constant_false});
  Append(globals, kOpTypePointer, {pointer_output, kStorageClassOutput, type_vec4});
  Append(globals, kOpVariable, {pointer_output, output_previous, kStorageClassOutput});
  Append(globals, kOpVariable, {pointer_output, output_current, kStorageClassOutput});
  Append(globals, kOpConstant, {type_int, constant_member, position_member});

  // The entry point: the shader with the last frame's constants, its position kept, then with this frame's.
  uint32_t label = bound++, call_previous = bound++, call_current = bound++, position_pointer = bound++;
  uint32_t position_previous = bound++, position_current = bound++;
  Append(functions, kOpFunction, {type_void, new_main, 0 /* FunctionControlMaskNone */, main_type});
  Append(functions, kOpLabel, {label});
  Append(functions, kOpStore, {flag, constant_true});
  Append(functions, kOpFunctionCall, {type_void, call_previous, main_function});
  Append(functions, kOpAccessChain, {pointer_output, position_pointer, position_variable, constant_member});
  Append(functions, kOpLoad, {type_vec4, position_previous, position_pointer});
  Append(functions, kOpStore, {output_previous, position_previous});
  Append(functions, kOpStore, {flag, constant_false});
  Append(functions, kOpFunctionCall, {type_void, call_current, main_function});
  Append(functions, kOpLoad, {type_vec4, position_current, position_pointer});
  Append(functions, kOpStore, {output_current, position_current});
  Append(functions, kOpReturn, {});
  Append(functions, kOpFunctionEnd, {});

  std::vector<uint32_t> module(words, words + kHeaderWords);
  module[3] = bound;
  for (const std::vector<uint32_t>* section : {&preamble, &debug, &processed, &annotations, &globals, &functions}) {
    module.insert(module.end(), section->begin(), section->end());
  }
  return module;
}

std::vector<uint32_t> MakePositionComputeShader(const uint32_t* words, size_t word_count) {
  constexpr uint32_t kOpTypeRuntimeArray = 29, kOpVectorShuffle = 79, kOpCompositeExtract = 81, kOpIAdd = 128,
                     kOpFAdd = 129, kOpFMul = 133, kOpULessThan = 176, kOpBitcastUint = 124;
  constexpr uint32_t kStorageClassInput = 1, kStorageClassStorageBuffer = 12;
  constexpr uint32_t kArrayStride = 6, kNonWritable = 24, kBuiltInVertexIndex = 42, kBuiltInGlobalInvocationId = 28;
  constexpr uint32_t kGLCompute = 5, kLocalSize = 17;
  if (word_count < kHeaderWords || words[1] < 0x00010400) return {};
  uint32_t bound = words[3];

  uint32_t main_function = 0, main_type = 0, type_void = 0, type_bool = 0, type_uint = 0, type_float = 0;
  uint32_t type_vec4 = 0, type_uvec3 = 0, position_struct = 0, position_member = 0, vertex_index = 0, last_set = 0;
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> pointers;  // pointer type -> storage class, pointee
  std::unordered_map<uint32_t, uint32_t> variables;                      // variable -> pointer type
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    if (!count || i + count > word_count) return {};
    const uint32_t* op = words + i + 1;
    switch (opcode) {
      case kOpEntryPoint: main_function = op[1]; break;
      case kOpTypeVoid: type_void = op[0]; break;
      case kOpTypeBool: type_bool = op[0]; break;
      case kOpTypeFloat:
        if (op[1] == 32) type_float = op[0];
        break;
      case kOpTypeInt:
        if (op[1] == 32 && !op[2]) type_uint = op[0];
        break;
      case kOpTypeVector:
        if (type_float && op[1] == type_float && op[2] == 4) type_vec4 = op[0];
        if (type_uint && op[1] == type_uint && op[2] == 3) type_uvec3 = op[0];
        break;
      case kOpTypePointer: pointers[op[0]] = {op[1], op[2]}; break;
      case kOpVariable: variables[op[1]] = op[0]; break;
      case kOpDecorate:
        if (count >= 4 && op[1] == kDecorationDescriptorSet) last_set = std::max(last_set, op[2]);
        if (count >= 4 && op[1] == kDecorationBuiltIn && op[2] == kBuiltInVertexIndex) vertex_index = op[0];
        break;
      case kOpMemberDecorate:
        if (count >= 5 && op[2] == kDecorationBuiltIn && op[3] == kBuiltInPosition) {
          position_struct = op[0];
          position_member = op[1];
        }
        break;
      case kOpFunction:
        if (op[1] == main_function) main_type = op[3];
        break;
      default: break;
    }
    i += count;
  }
  uint32_t position_variable = 0, index_type = 0;
  // The variables between stages and the block types of the outputs: their decorations go.
  std::unordered_map<uint32_t, bool> undecorated;
  for (const auto& [variable, type] : variables) {
    auto pointer = pointers.find(type);
    if (pointer == pointers.end()) return {};
    auto [storage_class, pointee] = pointer->second;
    if (storage_class != kStorageClassInput && storage_class != kStorageClassOutput) continue;
    undecorated[variable] = true;
    if (position_struct && pointee == position_struct) {
      position_variable = variable;
      undecorated[pointee] = true;
    }
    if (variable == vertex_index) index_type = pointee;
  }
  if (!main_function || !main_type || !type_void || !type_bool || !type_uint || !type_vec4 || !position_variable ||
      !vertex_index || !index_type) {
    return {};
  }

  std::vector<uint32_t> preamble, debug, processed, annotations, globals, functions;
  const uint32_t new_main = bound++, invocation = bound++, indices = bound++, positions = bound++, block = bound++;
  bool in_functions = false;
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    const uint32_t* instruction = words + i;
    const uint32_t* op = instruction + 1;
    i += count;
    if (opcode == kOpFunction) in_functions = true;
    if (in_functions) {
      functions.insert(functions.end(), instruction, instruction + count);
      continue;
    }
    switch (opcode) {
      case kOpCapability: case kOpExtension: case kOpExtInstImport: case kOpMemoryModel:
        preamble.insert(preamble.end(), instruction, instruction + count);
        break;
      case kOpEntryPoint: {
        size_t start = preamble.size();
        preamble.insert(preamble.end(), instruction, instruction + count);
        preamble[start + 1] = kGLCompute;
        preamble[start + 2] = new_main;
        preamble.insert(preamble.end(), {invocation, indices, positions, block});
        preamble[start] = (uint32_t(preamble.size() - start) << 16) | kOpEntryPoint;
        Append(preamble, kOpExecutionMode, {new_main, kLocalSize, 64, 1, 1});
        break;
      }
      case kOpExecutionMode: case kOpExecutionModeId: {
        // The float controls stay; a vertex shader has no other mode.
        size_t start = preamble.size();
        preamble.insert(preamble.end(), instruction, instruction + count);
        if (preamble[start + 1] == main_function) preamble[start + 1] = new_main;
        break;
      }
      case kOpSourceContinued: case kOpSource: case kOpSourceExtension: case kOpName: case kOpMemberName:
      case kOpString:
        debug.insert(debug.end(), instruction, instruction + count);
        break;
      case kOpModuleProcessed:
        processed.insert(processed.end(), instruction, instruction + count);
        break;
      case kOpDecorate: case kOpMemberDecorate: case kOpDecorationGroup: case kOpGroupDecorate:
      case kOpGroupMemberDecorate: case kOpDecorateId: case kOpDecorateString: case kOpMemberDecorateString:
        if (!undecorated.count(op[0])) annotations.insert(annotations.end(), instruction, instruction + count);
        break;
      case kOpTypePointer: case kOpVariable: {
        size_t start = globals.size();
        globals.insert(globals.end(), instruction, instruction + count);
        uint32_t& storage_class = globals[start + (opcode == kOpTypePointer ? 2 : 3)];
        if (storage_class == kStorageClassInput || storage_class == kStorageClassOutput) {
          storage_class = kStorageClassPrivate;
        }
        break;
      }
      default:
        globals.insert(globals.end(), instruction, instruction + count);
        break;
    }
  }

  const uint32_t set = last_set + 1;
  if (!type_uvec3) {
    type_uvec3 = bound++;
    Append(globals, kOpTypeVector, {type_uvec3, type_uint, 3});
  }
  const uint32_t array_uint = bound++, array_vec4 = bound++, struct_indices = bound++, struct_positions = bound++,
                 struct_draw = bound++, pointer_indices = bound++, pointer_positions = bound++, pointer_draw = bound++,
                 pointer_invocation = bound++, pointer_uint = bound++, pointer_vec4 = bound++, pointer_member = bound++,
                 pointer_member_vec4 = bound++, pointer_private_vec4 = bound++;
  uint32_t constants[4];
  for (uint32_t i = 0; i < 4; ++i) {
    constants[i] = bound++;
    Append(globals, kOpConstant, {type_uint, constants[i], i});
  }
  const uint32_t constant_position = bound++;
  Append(globals, kOpConstant, {type_uint, constant_position, position_member});
  AppendName(debug, struct_indices, "RtIndices");
  AppendName(debug, indices, "RtIndices");
  AppendName(debug, struct_positions, "RtPositions");
  AppendName(debug, positions, "RtPositions");
  AppendName(debug, struct_draw, "RtDraw");
  AppendName(debug, block, "RtDraw");
  Append(annotations, kOpDecorate, {invocation, kDecorationBuiltIn, kBuiltInGlobalInvocationId});
  Append(annotations, kOpDecorate, {array_uint, kArrayStride, 4});
  Append(annotations, kOpDecorate, {array_vec4, kArrayStride, 16});
  for (uint32_t type : {struct_indices, struct_positions, struct_draw}) {
    Append(annotations, kOpDecorate, {type, kDecorationBlock});
    Append(annotations, kOpMemberDecorate, {type, 0, kDecorationOffset, 0});
  }
  Append(annotations, kOpMemberDecorate, {struct_indices, 0, kNonWritable});
  Append(annotations, kOpMemberDecorate, {struct_draw, 1, kDecorationOffset, 4});
  Append(annotations, kOpMemberDecorate, {struct_draw, 2, kDecorationOffset, 16});
  Append(annotations, kOpMemberDecorate, {struct_draw, 3, kDecorationOffset, 32});
  uint32_t binding = 0;
  for (uint32_t variable : {indices, positions, block}) {
    Append(annotations, kOpDecorate, {variable, kDecorationDescriptorSet, set});
    Append(annotations, kOpDecorate, {variable, kDecorationBinding, binding++});
  }
  Append(globals, kOpTypeRuntimeArray, {array_uint, type_uint});
  Append(globals, kOpTypeRuntimeArray, {array_vec4, type_vec4});
  Append(globals, kOpTypeStruct, {struct_indices, array_uint});
  Append(globals, kOpTypeStruct, {struct_positions, array_vec4});
  Append(globals, kOpTypeStruct, {struct_draw, type_uint, type_uint, type_vec4, type_vec4});
  Append(globals, kOpTypePointer, {pointer_indices, kStorageClassStorageBuffer, struct_indices});
  Append(globals, kOpTypePointer, {pointer_positions, kStorageClassStorageBuffer, struct_positions});
  Append(globals, kOpTypePointer, {pointer_draw, kStorageClassUniform, struct_draw});
  Append(globals, kOpTypePointer, {pointer_invocation, kStorageClassInput, type_uvec3});
  Append(globals, kOpTypePointer, {pointer_uint, kStorageClassStorageBuffer, type_uint});
  Append(globals, kOpTypePointer, {pointer_vec4, kStorageClassStorageBuffer, type_vec4});
  Append(globals, kOpTypePointer, {pointer_member, kStorageClassUniform, type_uint});
  Append(globals, kOpTypePointer, {pointer_member_vec4, kStorageClassUniform, type_vec4});
  Append(globals, kOpTypePointer, {pointer_private_vec4, kStorageClassPrivate, type_vec4});
  Append(globals, kOpVariable, {pointer_invocation, invocation, kStorageClassInput});
  Append(globals, kOpVariable, {pointer_indices, indices, kStorageClassStorageBuffer});
  Append(globals, kOpVariable, {pointer_positions, positions, kStorageClassStorageBuffer});
  Append(globals, kOpVariable, {pointer_draw, block, kStorageClassUniform});

  auto emit = [&](uint32_t opcode, uint32_t type, std::initializer_list<uint32_t> operands) {
    uint32_t result = bound++;
    functions.push_back((uint32_t(operands.size() + 3) << 16) | opcode);
    functions.insert(functions.end(), {type, result});
    functions.insert(functions.end(), operands);
    return result;
  };
  Append(functions, kOpFunction, {type_void, new_main, 0 /* FunctionControlMaskNone */, main_type});
  Append(functions, kOpLabel, {bound++});
  const uint32_t id = emit(kOpCompositeExtract, type_uint, {emit(kOpLoad, type_uvec3, {invocation}), 0});
  const uint32_t first = emit(kOpLoad, type_uint, {emit(kOpAccessChain, pointer_member, {block, constants[0]})});
  const uint32_t last = emit(kOpLoad, type_uint, {emit(kOpAccessChain, pointer_member, {block, constants[1]})});
  // The last group's invocations past the last vertex make the last one again.
  const uint32_t wanted = emit(kOpIAdd, type_uint, {first, id});
  const uint32_t at = emit(kOpSelect, type_uint, {emit(kOpULessThan, type_bool, {wanted, last}), wanted, last});
  uint32_t index = emit(kOpLoad, type_uint, {emit(kOpAccessChain, pointer_uint, {indices, constants[0], at})});
  if (index_type != type_uint) index = emit(kOpBitcastUint, index_type, {index});
  Append(functions, kOpStore, {vertex_index, index});
  emit(kOpFunctionCall, type_void, {main_function});
  const uint32_t clip =
      emit(kOpLoad, type_vec4, {emit(kOpAccessChain, pointer_private_vec4, {position_variable, constant_position})});
  const uint32_t clip_scale =
      emit(kOpLoad, type_vec4, {emit(kOpAccessChain, pointer_member_vec4, {block, constants[2]})});
  const uint32_t w_scale = emit(kOpLoad, type_vec4, {emit(kOpAccessChain, pointer_member_vec4, {block, constants[3]})});
  const uint32_t w = emit(kOpVectorShuffle, type_vec4, {clip, clip, 3, 3, 3, 3});
  const uint32_t view = emit(kOpFAdd, type_vec4, {emit(kOpFMul, type_vec4, {clip, clip_scale}),
                                                  emit(kOpFMul, type_vec4, {w, w_scale})});
  Append(functions, kOpStore, {emit(kOpAccessChain, pointer_vec4, {positions, constants[0], at}), view});
  Append(functions, kOpReturn, {});
  Append(functions, kOpFunctionEnd, {});

  std::vector<uint32_t> module(words, words + kHeaderWords);
  module[3] = bound;
  for (const std::vector<uint32_t>* section : {&preamble, &debug, &processed, &annotations, &globals, &functions}) {
    module.insert(module.end(), section->begin(), section->end());
  }
  return module;
}

namespace {

// More of the specification, for the specialization (D146).
constexpr uint32_t kOpTypeArray = 28, kOpConstantComposite = 44, kOpCopyObject = 83, kOpBitcast = 124;
constexpr uint32_t kDecorationArrayStride = 6;

// The loads of a uniform block's 32-bit words at constant offsets.
struct UniformLoad {
  size_t at;            // the OpLoad's first word in the module
  uint32_t type, result;
  uint32_t first_word;  // dword index in the block
  uint32_t words;       // 1 to 4
  bool cast;            // not a uint scalar or uint vector: an OpBitcast from one
};
struct UniformLoads {
  bool ok = false;
  std::vector<UniformLoad> loads;
  uint32_t uint_type = 0;                               // OpTypeInt 32 0, if the module has it
  std::unordered_map<uint32_t, uint32_t> uint_vectors;  // component count -> its uint vector type
  size_t first_function = 0;                            // the first OpFunction's word
};

UniformLoads FindUniformLoads(const uint32_t* words, size_t word_count, const std::string& variable_name) {
  UniformLoads result;
  if (word_count < kHeaderWords) return result;
  struct Scalar {
    bool is_float, is_signed;
    uint32_t width;
  };
  std::unordered_map<uint32_t, Scalar> scalars;
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> vectors;  // type -> component type, count
  std::unordered_map<uint32_t, uint32_t> arrays;                        // type -> element type
  std::unordered_map<uint32_t, std::vector<uint32_t>> structs;          // type -> member types
  std::unordered_map<uint32_t, uint32_t> pointers;                      // pointer type -> pointee
  std::unordered_map<uint32_t, uint32_t> constants;                     // 32-bit integer constants
  std::unordered_map<uint64_t, uint32_t> member_offsets;                // struct << 32 | member -> byte offset
  std::unordered_map<uint32_t, uint32_t> strides;                       // array type -> stride
  // The block variable, then every pointer into it with a known byte offset: pointer -> offset, pointee type.
  uint32_t variable = 0;
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> chains;
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    if (!count || i + count > word_count) return {};
    const uint32_t* op = words + i + 1;
    switch (opcode) {
      case kOpName:
        if (count >= 3 && ReadString(op + 1, count - 2) == variable_name) variable = op[0];
        break;
      case kOpTypeInt:
        if (count >= 4) scalars[op[0]] = {false, op[2] != 0, op[1]};
        if (count >= 4 && op[1] == 32 && !op[2] && !result.uint_type) result.uint_type = op[0];
        break;
      case kOpTypeFloat:
        if (count >= 3) scalars[op[0]] = {true, true, op[1]};
        break;
      case kOpTypeVector:
        if (count >= 4) {
          vectors[op[0]] = {op[1], op[2]};
          if (result.uint_type && op[1] == result.uint_type) result.uint_vectors.emplace(op[2], op[0]);
        }
        break;
      case kOpTypeArray:
        if (count >= 4) arrays[op[0]] = op[1];
        break;
      case kOpTypeStruct:
        structs[op[0]].assign(op + 1, op + count - 1);
        break;
      case kOpTypePointer:
        if (count >= 4) pointers[op[0]] = op[2];
        break;
      case kOpConstant: {
        auto scalar = scalars.find(op[0]);
        if (count >= 4 && scalar != scalars.end() && !scalar->second.is_float && scalar->second.width == 32) {
          constants[op[1]] = op[2];
        }
        break;
      }
      case kOpDecorate:
        if (count >= 4 && op[1] == kDecorationArrayStride) strides[op[0]] = op[2];
        break;
      case kOpMemberDecorate:
        if (count >= 5 && op[2] == kDecorationOffset) member_offsets[(uint64_t(op[0]) << 32) | op[1]] = op[3];
        break;
      case kOpVariable:
        if (count >= 4 && variable && op[1] == variable) {
          auto pointee = pointers.find(op[0]);
          if (pointee != pointers.end()) chains[variable] = {0, pointee->second};
        }
        break;
      case kOpFunction:
        if (!result.first_function) result.first_function = i;
        break;
      case kOpAccessChain:
      case kOpInBoundsAccessChain: {
        auto base = count >= 4 ? chains.find(op[2]) : chains.end();
        if (base == chains.end()) break;
        uint32_t offset = base->second.first, type = base->second.second;
        bool known = true;
        for (uint32_t k = 3; known && k + 1 < count; ++k) {
          auto index = constants.find(op[k]);
          if (index == constants.end()) {
            known = false;
          } else if (auto s = structs.find(type); s != structs.end()) {
            auto member = member_offsets.find((uint64_t(type) << 32) | index->second);
            known = index->second < s->second.size() && member != member_offsets.end();
            if (known) {
              offset += member->second;
              type = s->second[index->second];
            }
          } else if (auto a = arrays.find(type); a != arrays.end()) {
            auto stride = strides.find(type);
            known = stride != strides.end();
            if (known) {
              offset += stride->second * index->second;
              type = a->second;
            }
          } else if (auto v = vectors.find(type); v != vectors.end()) {
            offset += 4 * index->second;
            type = v->second.first;
          } else {
            known = false;
          }
        }
        if (known) chains[op[1]] = {offset, type};
        break;
      }
      case kOpLoad: {
        auto pointer = count >= 4 ? chains.find(op[2]) : chains.end();
        if (pointer == chains.end() || (pointer->second.first & 3)) break;
        uint32_t component = op[0], n = 1;
        if (auto v = vectors.find(op[0]); v != vectors.end()) {
          component = v->second.first;
          n = v->second.second;
        }
        auto scalar = scalars.find(component);
        if (scalar == scalars.end() || scalar->second.width != 32 || n > 4) break;
        bool cast = scalar->second.is_float || scalar->second.is_signed;
        result.loads.push_back({i, op[0], op[1], pointer->second.first / 4, n, cast});
        break;
      }
      default:
        break;
    }
    i += count;
  }
  result.ok = variable && result.first_function;
  return result;
}

bool InRanges(const UniformLoad& load, const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges) {
  uint32_t first = load.first_word * 4, end = (load.first_word + load.words) * 4;
  for (const auto& [range_first, range_end] : byte_ranges) {
    if (first >= range_first && end <= range_end) return true;
  }
  return false;
}

}  // namespace

std::vector<uint32_t> FindUniformWords(const uint32_t* words, size_t word_count, const std::string& variable,
                                       const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges) {
  std::vector<uint32_t> indices;
  UniformLoads found = FindUniformLoads(words, word_count, variable);
  if (!found.ok) return indices;
  for (const UniformLoad& load : found.loads) {
    if (!InRanges(load, byte_ranges)) continue;
    for (uint32_t k = 0; k < load.words; ++k) indices.push_back(load.first_word + k);
  }
  std::sort(indices.begin(), indices.end());
  indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
  return indices;
}

std::vector<uint32_t> SpecializeUniformWords(const uint32_t* words, size_t word_count, const std::string& variable,
                                             const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges,
                                             const std::vector<uint32_t>& indices, const uint32_t* values) {
  UniformLoads found = FindUniformLoads(words, word_count, variable);
  if (!found.ok) return {};
  uint32_t bound = words[3];
  // New types and constants, at the end of the global section (before the first function).
  std::vector<uint32_t> globals;
  uint32_t uint_type = found.uint_type;
  if (!uint_type) {
    uint_type = bound++;
    Append(globals, kOpTypeInt, {uint_type, 32, 0});
  }
  auto value_of = [&](uint32_t word, uint32_t& value) {
    auto it = std::lower_bound(indices.begin(), indices.end(), word);
    if (it == indices.end() || *it != word) return false;
    value = values[it - indices.begin()];
    return true;
  };
  std::unordered_map<size_t, std::array<uint32_t, 4>> replacements;  // OpLoad word -> its replacement
  for (const UniformLoad& load : found.loads) {
    if (!InRanges(load, byte_ranges)) continue;
    uint32_t load_values[4];
    bool all = true;
    for (uint32_t k = 0; all && k < load.words; ++k) all = value_of(load.first_word + k, load_values[k]);
    if (!all) continue;
    uint32_t components[4];
    for (uint32_t k = 0; k < load.words; ++k) {
      components[k] = bound++;
      Append(globals, kOpConstant, {uint_type, components[k], load_values[k]});
    }
    uint32_t source = components[0];
    if (load.words > 1) {
      uint32_t& vector_type = found.uint_vectors[load.words];
      if (!vector_type) {
        vector_type = bound++;
        Append(globals, kOpTypeVector, {vector_type, uint_type, load.words});
      }
      source = bound++;
      globals.push_back(((3 + load.words) << 16) | kOpConstantComposite);
      globals.insert(globals.end(), {vector_type, source});
      globals.insert(globals.end(), components, components + load.words);
    }
    replacements[load.at] = {(4u << 16) | (load.cast ? kOpBitcast : kOpCopyObject), load.type, load.result, source};
  }
  if (replacements.empty()) return {};
  std::vector<uint32_t> module(words, words + kHeaderWords);
  module.reserve(word_count + globals.size());
  module[3] = bound;
  for (size_t i = kHeaderWords; i < word_count;) {
    uint32_t count = words[i] >> 16;
    if (i == found.first_function) module.insert(module.end(), globals.begin(), globals.end());
    auto replacement = replacements.find(i);
    if (replacement != replacements.end()) {
      module.insert(module.end(), replacement->second.begin(), replacement->second.end());
    } else {
      module.insert(module.end(), words + i, words + i + count);
    }
    i += count;
  }
  return module;
}

namespace {

// More of the specification, for the clamped colors (D-next-31).
constexpr uint32_t kOpExtInst = 12, kOpVectorShuffle = 79;
constexpr uint32_t kGlslNClamp = 81;

}  // namespace

std::vector<uint32_t> ClampColorOutputs(const uint32_t* words, size_t word_count) {
  if (word_count < kHeaderWords) return {};
  uint32_t bound = words[3];
  uint32_t glsl = 0, constants = 0, clamp_struct = 0, clamp_member = 0;
  uint32_t type_float = 0, type_vec4 = 0, type_int = 0, pointer_vec4 = 0;
  size_t functions = 0;  // where the first one starts: after every type, constant and variable
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> pointers;  // pointer type -> storage class, pointee
  std::unordered_map<uint32_t, uint32_t> outputs, locations;             // variable -> pointer type, location
  for (size_t i = kHeaderWords; i < word_count;) {
    const uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    if (!count || i + count > word_count) return {};
    const uint32_t* op = words + i + 1;
    switch (opcode) {
      case kOpExtInstImport:
        if (ReadString(op + 1, count - 2) == "GLSL.std.450") glsl = op[0];
        break;
      case kOpName:
        if (count >= 3 && ReadString(op + 1, count - 2) == "xe_uniform_system_constants") constants = op[0];
        break;
      case kOpMemberName:
        if (count >= 4 && ReadString(op + 2, count - 3) == "edram_rt_clamp") {
          clamp_struct = op[0];
          clamp_member = op[1];
        }
        break;
      case kOpTypeFloat:
        if (op[1] == 32) type_float = op[0];
        break;
      case kOpTypeInt:
        if (op[1] == 32 && !type_int) type_int = op[0];
        break;
      case kOpTypeVector:
        if (type_float && op[1] == type_float && op[2] == 4) type_vec4 = op[0];
        break;
      case kOpTypePointer:
        pointers[op[0]] = {op[1], op[2]};
        if (op[1] == kStorageClassUniform && type_vec4 && op[2] == type_vec4) pointer_vec4 = op[0];
        break;
      case kOpVariable:
        if (op[2] == kStorageClassOutput) outputs[op[1]] = op[0];
        break;
      case kOpDecorate:
        if (count >= 4 && op[1] == kDecorationLocation) locations[op[0]] = op[2];
        break;
      case kOpFunction:
        if (!functions) functions = i;
        break;
      default: break;
    }
    i += count;
  }
  if (!glsl || !constants || !clamp_struct || !type_vec4 || !type_int || !functions) return {};
  auto target_of = [&](uint32_t variable) -> int {
    auto output = outputs.find(variable);
    auto location = locations.find(variable);
    if (output == outputs.end() || location == locations.end() || location->second > 3) return -1;
    return pointers[output->second].second == type_vec4 ? int(location->second) : -1;
  };

  std::vector<uint32_t> out(words, words + functions);
  if (!pointer_vec4) {
    pointer_vec4 = bound++;
    Append(out, kOpTypePointer, {pointer_vec4, kStorageClassUniform, type_vec4});
  }
  const uint32_t member = bound++;
  Append(out, kOpConstant, {type_int, member, clamp_member});
  uint32_t targets[4];
  for (uint32_t i = 0; i < 4; ++i) {
    targets[i] = bound++;
    Append(out, kOpConstant, {type_int, targets[i], i});
  }
  bool patched = false;
  for (size_t i = functions; i < word_count;) {
    const uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    const uint32_t* op = words + i + 1;
    const int target = opcode == kOpStore ? target_of(op[0]) : -1;
    if (target < 0) {
      out.insert(out.end(), words + i, words + i + count);
    } else {
      const uint32_t chain = bound++, bounds = bound++, low = bound++, high = bound++, color = bound++;
      Append(out, kOpAccessChain, {pointer_vec4, chain, constants, member, targets[target]});
      Append(out, kOpLoad, {type_vec4, bounds, chain});
      Append(out, kOpVectorShuffle, {type_vec4, low, bounds, bounds, 0, 0, 0, 1});
      Append(out, kOpVectorShuffle, {type_vec4, high, bounds, bounds, 2, 2, 2, 3});
      Append(out, kOpExtInst, {type_vec4, color, glsl, kGlslNClamp, op[1], low, high});
      Append(out, kOpStore, {op[0], color});
      patched = true;
    }
    i += count;
  }
  if (!patched) return {};
  out[3] = bound;
  return out;
}

std::vector<uint32_t> CartoonColor(const uint32_t* words, size_t word_count, const std::string& image,
                                   const Cartoon& cartoon) {
  constexpr uint32_t kOpExtInst = 12, kOpConstantComposite = 44, kOpCompositeConstruct = 80, kOpCompositeExtract = 81,
                     kOpSampledImage = 86, kOpImageSampleImplicitLod = 87, kOpImageSampleExplicitLod = 88,
                     kOpFAdd = 129, kOpFSub = 131, kOpFMul = 133, kOpFDiv = 136, kOpFwidth = 209;
  constexpr uint32_t kGlslFloor = 8, kGlslFract = 10, kGlslExp2 = 29, kGlslLog2 = 30, kGlslFMin = 37, kGlslFMax = 40,
                     kGlslFClamp = 43;
  if (word_count < kHeaderWords) return {};
  uint32_t bound = words[3];
  uint32_t glsl = 0, image_variable = 0, type_float = 0, type_vec4 = 0, pointer_private = 0, output = 0;
  size_t functions = 0;  // where the first one starts: after every type, constant and variable
  std::unordered_map<uint32_t, uint32_t> pointees, outputs;  // pointer type -> pointee; output variable -> pointer type
  std::unordered_map<uint32_t, uint32_t> locations;
  for (size_t i = kHeaderWords; i < word_count;) {
    const uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    if (!count || i + count > word_count) return {};
    const uint32_t* op = words + i + 1;
    switch (opcode) {
      case kOpExtInstImport:
        if (ReadString(op + 1, count - 2) == "GLSL.std.450") glsl = op[0];
        break;
      case kOpName:
        if (count >= 3 && ReadString(op + 1, count - 2) == image) image_variable = op[0];
        break;
      case kOpTypeFloat:
        if (op[1] == 32) type_float = op[0];
        break;
      case kOpTypeVector:
        if (type_float && op[1] == type_float && op[2] == 4) type_vec4 = op[0];
        break;
      case kOpTypePointer:
        pointees[op[0]] = op[2];
        if (op[1] == kStorageClassPrivate && type_vec4 && op[2] == type_vec4) pointer_private = op[0];
        break;
      case kOpVariable:
        if (op[2] == kStorageClassOutput) outputs[op[1]] = op[0];
        break;
      case kOpDecorate:
        if (count >= 4 && op[1] == kDecorationLocation) locations[op[0]] = op[2];
        break;
      case kOpFunction:
        if (!functions) functions = i;
        break;
      default: break;
    }
    i += count;
  }
  for (const auto& [variable, pointer] : outputs) {
    const auto location = locations.find(variable);
    if (location != locations.end() && location->second == 0 && pointees[pointer] == type_vec4) output = variable;
  }
  if (!glsl || !type_vec4 || !output || !functions || (!cartoon.paint && !image_variable)) return {};

  std::vector<uint32_t> globals;
  auto constant = [&](float value) {
    const uint32_t id = bound++;
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    Append(globals, kOpConstant, {type_float, id, bits});
    return id;
  };
  if (!pointer_private) {
    pointer_private = bound++;
    Append(globals, kOpTypePointer, {pointer_private, kStorageClassPrivate, type_vec4});
  }
  const uint32_t zero = constant(0.0f), one = constant(1.0f), small = constant(1.0f / 256.0f);
  const uint32_t darkest = constant(0.02f), slope = constant(std::max(cartoon.soft, 1e-4f));
  const uint32_t to_first = constant(cartoon.place + cartoon.soft * 0.5f - std::log2(cartoon.top) / cartoon.band);
  const uint32_t stops = constant(1.0f / cartoon.band), band = constant(cartoon.band), top = constant(cartoon.top);
  const uint32_t white = bound++, albedo = bound++;
  Append(globals, kOpConstantComposite, {type_vec4, white, one, one, one, one});
  Append(globals, kOpVariable, {pointer_private, albedo, kStorageClassPrivate, white});

  std::vector<uint32_t> out(words, words + kHeaderWords);
  std::unordered_map<uint32_t, bool> images;  // the loads of the image, and what samples them
  bool patched = false, sampled = false;
  for (size_t i = kHeaderWords; i < word_count;) {
    const uint32_t opcode = words[i] & 0xFFFF, count = words[i] >> 16;
    const uint32_t* op = words + i + 1;
    if (i == functions) out.insert(out.end(), globals.begin(), globals.end());
    if (opcode == kOpEntryPoint && words[1] >= 0x00010400) {
      // From SPIR-V 1.4 the entry point lists every variable it uses.
      out.push_back(((count + 1) << 16) | kOpEntryPoint);
      out.insert(out.end(), op, op + count - 1);
      out.push_back(albedo);
      i += count;
      continue;
    }
    // The translator first clears the output, before any texture is sampled: only the color itself is patched.
    if (opcode != kOpStore || op[0] != output || (!cartoon.paint && !sampled)) {
      out.insert(out.end(), words + i, words + i + count);
      if (opcode == kOpLoad && op[2] == image_variable) images[op[1]] = true;
      if (opcode == kOpSampledImage && images.count(op[2])) images[op[1]] = true;
      if ((opcode == kOpImageSampleImplicitLod || opcode == kOpImageSampleExplicitLod) && op[0] == type_vec4 &&
          images.count(op[2])) {
        Append(out, kOpStore, {albedo, op[1]});
        sampled = true;
      }
      i += count;
      continue;
    }
    patched = true;
    auto unary = [&](uint32_t function, uint32_t a) {
      const uint32_t id = bound++;
      Append(out, kOpExtInst, {type_float, id, glsl, function, a});
      return id;
    };
    auto binary = [&](uint32_t function, uint32_t a, uint32_t b) {
      const uint32_t id = bound++;
      Append(out, kOpExtInst, {type_float, id, glsl, function, a, b});
      return id;
    };
    auto math = [&](uint32_t operation, uint32_t a, uint32_t b) {
      const uint32_t id = bound++;
      Append(out, operation, {type_float, id, a, b});
      return id;
    };
    std::array<uint32_t, 4> color;
    auto extract = [&](uint32_t vector, uint32_t component) {
      const uint32_t id = bound++;
      Append(out, kOpCompositeExtract, {type_float, id, vector, component});
      return id;
    };
    for (uint32_t c = 0; c < 4; ++c) color[c] = extract(op[1], c);
    const uint32_t result = bound++;
    if (cartoon.paint) {
      Append(out, kOpCompositeConstruct, {type_vec4, result, one, zero, one, color[3]});
    } else {
      const uint32_t own = bound++;
      Append(out, kOpLoad, {type_vec4, own, albedo});
      uint32_t base = binary(kGlslFMax, binary(kGlslFMax, extract(own, 0), extract(own, 1)), extract(own, 2));
      if (cartoon.gamma_albedo) base = math(kOpFMul, base, base);
      const uint32_t brightest = binary(kGlslFMax, binary(kGlslFMax, color[0], color[1]), color[2]);
      const uint32_t light =
          binary(kGlslFMax, math(kOpFDiv, brightest, binary(kGlslFMax, base, darkest)), small);
      // The nearest step, 0 the brightest and -1 the next below; its edge as wide as a pixel.
      const uint32_t height = math(kOpFAdd, math(kOpFMul, unary(kGlslLog2, light), stops), to_first);
      const uint32_t width = bound++;
      Append(out, kOpFwidth, {type_float, width, height});
      const uint32_t edge = bound++;
      Append(out, kOpExtInst, {type_float, edge, glsl, kGlslFClamp,
                               math(kOpFDiv, unary(kGlslFract, height), binary(kGlslFMax, width, slope)), zero, one});
      const uint32_t step = math(kOpFAdd, math(kOpFSub, unary(kGlslFloor, height), one), edge);
      const uint32_t stepped =
          math(kOpFMul, unary(kGlslExp2, math(kOpFMul, binary(kGlslFMin, step, zero), band)), top);
      const uint32_t scale = math(kOpFDiv, stepped, light);
      const uint32_t red = math(kOpFMul, color[0], scale), green = math(kOpFMul, color[1], scale),
                     blue = math(kOpFMul, color[2], scale);
      Append(out, kOpCompositeConstruct, {type_vec4, result, red, green, blue, color[3]});
    }
    Append(out, kOpStore, {output, result});
    i += count;
  }
  if (!patched) return {};
  out[3] = bound;
  return out;
}

}  // namespace native_x_renderer::spirv

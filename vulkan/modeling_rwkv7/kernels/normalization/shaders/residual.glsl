// Byte offsets refer to the original FP16 tensor. For a fused projection
// reproduce gemv_f16_reduce's pairwise FP32 sum and FP16 rounding.
layout(constant_id = 0) const bool SPLIT4 = false;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Partial { vec4 d[]; };

uvec2 residual4(uint64_t addr, uint64_t offset, uint64_t step) {
  if (!SPLIT4) return Uvec2In(addr + offset).d[0];
  uint64_t p = addr + offset * 2ul;
  vec4 sum = (Partial(p).d[0] + Partial(p + step).d[0]) +
             (Partial(p + 2ul * step).d[0] + Partial(p + 3ul * step).d[0]);
  return pack_f16x4(sum);
}

float residual1(uint64_t addr, uint64_t offset, uint64_t step) {
  if (!SPLIT4) return load_f16(addr + offset);
  return unpack_f16x4(residual4(addr, offset & ~7ul, step))[uint(offset >> 1) & 3u];
}

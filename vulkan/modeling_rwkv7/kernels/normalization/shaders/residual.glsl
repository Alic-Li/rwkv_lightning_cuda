// Byte offsets refer to the original FP16 tensor. For a fused projection
// reproduce gemv_f16_reduce's FP32 addition order and FP16 rounding.
layout(constant_id = 0) const uint PLANES = 0u;
const bool FUSED = PLANES != 0u;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Partial { vec4 d[]; };

uvec2 residual4(uint64_t addr, uint64_t offset, uint64_t step) {
  if (!FUSED) return Uvec2In(addr + offset).d[0];
  uint64_t p = addr + offset * 2ul;
#ifdef TMIX_FFN_RESIDUAL
  if (PLANES == 5u) {
    // gemv_f16_reduce uses its sequential default case for five splits.
    vec4 acc = vec4(0.0) + Partial(p).d[0] + Partial(p + step).d[0];
    acc += Partial(p + 2ul * step).d[0];
    acc += Partial(p + 3ul * step).d[0];
    acc += Partial(p + 4ul * step).d[0];
    return pack_f16x4(acc);
  }
#endif
  vec4 sum = Partial(p).d[0] + Partial(p + step).d[0];
  if (PLANES == 4u) sum += Partial(p + 2ul * step).d[0] + Partial(p + 3ul * step).d[0];
  return pack_f16x4(sum);
}

float residual1(uint64_t addr, uint64_t offset, uint64_t step) {
  if (!FUSED) return load_f16(addr + offset);
  return unpack_f16x4(residual4(addr, offset & ~7ul, step))[uint(offset >> 1) & 3u];
}

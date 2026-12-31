// Byte offsets refer to the original FP16 tensor. For a fused projection
// reproduce gemv_f16_reduce's FP32 addition order and FP16 rounding.
layout(constant_id = 0) const uint PLANES = 0u;
const bool FUSED = PLANES != 0u;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Partial { vec4 d[]; };

uvec2 rounded_residual(vec4 sum) {
  // Keep the intermediate binary16 rounding observable when the
  // driver contracts a pack/unpack pair across the residual addition.
  uvec4 bits = floatBitsToUint(sum);
  uvec4 mag = bits & 0x7fffffffu;
  // Round to nearest even. Subnormals have a fixed 2^-24 step.
  uvec4 rounded = (mag + 0xfffu + ((mag >> 13u) & 1u)) & 0xffffe000u;
  vec4 tiny = roundEven(abs(sum) * 16777216.0) / 16777216.0;
  rounded = mix(rounded, floatBitsToUint(tiny), lessThan(mag, uvec4(0x38800000u)));
  rounded = mix(rounded, uvec4(0x7f800000u), greaterThanEqual(mag, uvec4(0x477ff000u)));
  rounded = mix(rounded, mag, greaterThan(mag, uvec4(0x7f800000u)));
  sum = uintBitsToFloat((bits & 0x80000000u) | rounded);
  return pack_f16x4(sum);
}

uvec2 residual4(uint64_t addr, uint64_t offset, uint64_t step) {
  if (!FUSED) return Uvec2In(addr + offset).d[0];
  uint64_t p = addr + offset * 2ul;
#ifdef TMIX_FFN_RESIDUAL
  if (PLANES == 6u) {
    // Keep the same three pair sums as gemv_f16_reduce.
    vec4 a = Partial(p).d[0] + Partial(p + step).d[0];
    vec4 b = Partial(p + 2ul * step).d[0] + Partial(p + 3ul * step).d[0];
    vec4 c = Partial(p + 4ul * step).d[0] + Partial(p + 5ul * step).d[0];
    return rounded_residual((a + b) + c);
  }
#endif
#ifdef W8_DECODE_RESIDUAL
  if (PLANES == 5u || PLANES == 8u) {
#elif defined(TMIX_FFN_RESIDUAL)
  if (PLANES == 5u) {
#endif
#if defined(TMIX_FFN_RESIDUAL) || defined(W8_DECODE_RESIDUAL)
    // The FP16 five-plane and W8 five/eight-plane reductions sum in order.
    vec4 acc = vec4(0.0) + Partial(p).d[0] + Partial(p + step).d[0];
    acc += Partial(p + 2ul * step).d[0];
    acc += Partial(p + 3ul * step).d[0];
    acc += Partial(p + 4ul * step).d[0];
#ifdef W8_DECODE_RESIDUAL
    if (PLANES == 8u) {
      acc += Partial(p + 5ul * step).d[0];
      acc += Partial(p + 6ul * step).d[0];
      acc += Partial(p + 7ul * step).d[0];
    }
#endif
    return rounded_residual(acc);
  }
#endif
  vec4 sum = Partial(p).d[0] + Partial(p + step).d[0];
  if (PLANES == 4u) sum += Partial(p + 2ul * step).d[0] + Partial(p + 3ul * step).d[0];
  return rounded_residual(sum);
}

float residual1(uint64_t addr, uint64_t offset, uint64_t step) {
  if (!FUSED) return load_f16(addr + offset);
  return unpack_f16x4(residual4(addr, offset & ~7ul, step))[uint(offset >> 1) & 3u];
}

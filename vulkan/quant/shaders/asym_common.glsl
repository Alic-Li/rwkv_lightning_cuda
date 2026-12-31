// Projection-major storage. z = projection * splits + split.
layout(push_constant) uniform PC {
  uint64_t x[3], q[3], sm[3], y[3];
  uint64_t partial;
  uint M, K, N, splits;
  uint64_t sums;
} pc;

layout(constant_id = 0) const int BITS = 4;
layout(constant_id = 1) const bool RELU_SQ = false;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Word { uint d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer V4 { uvec4 d[]; };

// Keep the inter-plane displacement 64-bit even for small array indices.
uint64_t partial_plane() {
  return pc.partial + uint64_t(gl_WorkGroupID.z) * pc.M * pc.N * 4ul;
}

// One quarter of a 32-weight group. The two W6 high planes are each
// a full word shared by the four lanes. Keep them packed until use.
uvec4 fetch_codes(uint p, uint index, uint part) {
  uint base = index * BITS;
  uint lo = Word(pc.q[p]).d[base + part];
  uint h4 = 0, h5 = 0;
  if (BITS == 6) {
    h4 = Word(pc.q[p]).d[base + 4] >> (part * 8);
    h5 = Word(pc.q[p]).d[base + 5] >> (part * 8);
  }
  return uvec4(lo, h4, h5, Word(pc.sm[p]).d[index]);
}

#ifndef SOFTWARE
// At 1024 the binary16 ULP is 1. Subtract exactly before scaling.
// The FP16 FMA has a single rounding, including at halfway cases.
f16vec2 code_pair(uvec4 w, uint j) {
  uint lo = w.x >> (4 * j);
  uint bits = 0x64006400u | (lo & 15u) | ((lo & 240u) << 12);
  if (BITS == 6) {
    uint h4 = w.y >> j, h5 = w.z >> j;
    bits |= ((h4 & 1u) << 4) | ((h4 & 2u) << 19);
    bits |= ((h5 & 1u) << 5) | ((h5 & 2u) << 20);
  }
  precise f16vec2 q = unpackFloat2x16(bits) - f16vec2(1024.0hf);
  return q;
}

uvec4 dequant8(uvec4 w) {
  f16vec2 sm = unpackFloat2x16(w.w);
  uvec4 result;
  [[unroll]] for (uint i = 0; i < 4; ++i) {
    precise f16vec2 v = fma(code_pair(w, 2 * i), sm.xx, sm.yy);
    result[i] = packFloat2x16(v);
  }
  return result;
}

f16vec4 finish4(vec4 v) {
  f16vec4 h = f16vec4(v);
  if (RELU_SQ) {
    h = max(h, f16vec4(0.0hf));
    h *= h;
  }
  return h;
}
#endif

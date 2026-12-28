// Inverse of store_group in pack_gemv_f16.comp. The caller accounts
// for the exact power-of-two scale before MMA or after scalar FP32 accumulation.
void unpack_group(uint64_t packed, uint k, out uvec4 w[4]) {
  const uvec4 a = Input(packed).d[k];
  const uvec4 b = Input(packed).d[k + 32u];
  const uvec4 c = Input(packed).d[k + 64u];
  w[0] = a & 0xbff8bff8u;
  w[1] = b & 0xbff8bff8u;
  w[2] = c & 0xbff8bff8u;
  w[3] = ((a & 0x00070007u) << 3) | ((b & 0x00070007u) << 6) | ((c & 0x00070007u) << 9) |
         ((a & 0x40004000u) >> 2) | ((b & 0x40004000u) >> 1) | ((c & 0x40004000u) << 1);
}

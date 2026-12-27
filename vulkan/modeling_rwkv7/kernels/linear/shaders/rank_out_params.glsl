#ifdef DIRECT_PARAMS
layout(push_constant, std430) uniform RankOutParams {
#else
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer RankOutParams {
#endif
  uint64_t x[4];
  uint64_t wt[4];
  uint64_t y[4];
  uint64_t v;
  uint64_t v_first;
  uint64_t v0;
  uint K[4];
  uint M;
  uint C;
#ifdef DIRECT_PARAMS
} p;
#else
};

layout(push_constant) uniform PC {
  uint64_t params;
} pc;
#endif

// Adjacent subgroups read consecutive 64 x 16 weight tiles.
uint fragment_offset(uint group, uint tile) {
  const uint band = 64u;
  return ((group / band) * (band * 64u) + tile * band + group % band) * 96u + gl_SubgroupInvocationID;
}

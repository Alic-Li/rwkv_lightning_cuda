#pragma once

// The attention output projection changes which WKV and low-rank grids
// work well together in a replayed decode graph.
enum class DecodeProjection { Standard, W8, PackedGemm };

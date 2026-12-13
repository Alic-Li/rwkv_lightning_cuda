package main

import (
	"bytes"
	"fmt"
)

const (
	nvmlReturnSuccess          = 0
	nvmlReturnInsufficientSize = 7
	nvmlTemperatureGPU         = 0
	nvmlValueNotAvailable      = ^uint64(0)
)

type nvmlProcSample struct {
	PID       int
	UsedBytes uint64
}

// sumOwnMemory sums the VRAM attributed to any PID in ours. When any matching
// PID reports NVML_VALUE_NOT_AVAILABLE (for example under Windows WDDM, where
// the OS kernel manages allocations), ok is false so the caller omits
// own_memory_bytes instead of reporting a misleading zero or partial sum.
func sumOwnMemory(procs []nvmlProcSample, ours map[int]bool) (uint64, bool) {
	var sum uint64
	for _, p := range procs {
		if !ours[p.PID] {
			continue
		}
		if p.UsedBytes == nvmlValueNotAvailable {
			return 0, false
		}
		sum += p.UsedBytes
	}
	return sum, true
}

// descendantPIDs returns root and every PID whose parent chain in parents
// reaches root. The hop limit guards against PID reuse cycles.
func descendantPIDs(root int, parents map[int]int) map[int]bool {
	if root <= 0 {
		return nil
	}
	out := map[int]bool{root: true}
	for pid := range parents {
		if pid <= 0 {
			continue
		}
		p := pid
		for hops := 0; hops < 128 && p > 0; hops++ {
			parent, ok := parents[p]
			if !ok || parent <= 0 || parent == p {
				break
			}
			if parent == root {
				out[pid] = true
				break
			}
			p = parent
		}
	}
	return out
}

func cStringBytes(buf []byte) string {
	if i := bytes.IndexByte(buf, 0); i >= 0 {
		buf = buf[:i]
	}
	return string(buf)
}

func nvmlErrorString(rc int) string {
	switch rc {
	case 0:
		return "success"
	case 1:
		return "uninitialized"
	case 2:
		return "invalid argument"
	case 3:
		return "not supported"
	case 4:
		return "no permission"
	case 5:
		return "already initialized"
	case 6:
		return "not found"
	case 7:
		return "insufficient size"
	case 8:
		return "insufficient power"
	case 9:
		return "driver not loaded"
	case 10:
		return "timeout"
	case 12:
		return "library not found"
	case 13:
		return "function not found"
	case 14:
		return "corrupted inforom"
	case 15:
		return "gpu lost"
	default:
		return fmt.Sprintf("error %d", rc)
	}
}

//go:build windows

package main

import (
	"os"
	"testing"
	"unsafe"
)

func TestWinNVMLStructABI(t *testing.T) {
	if got := unsafe.Sizeof(nvmlMemory{}); got != 24 {
		t.Fatalf("sizeof(nvmlMemory) = %d, want 24", got)
	}
	if got := unsafe.Sizeof(nvmlUtilization{}); got != 8 {
		t.Fatalf("sizeof(nvmlUtilization) = %d, want 8", got)
	}
	if got := unsafe.Sizeof(nvmlProcessInfoV1{}); got != 16 {
		t.Fatalf("sizeof(nvmlProcessInfoV1) = %d, want 16", got)
	}
	if got := unsafe.Offsetof(nvmlProcessInfoV1{}.UsedGPUMemory); got != 8 {
		t.Fatalf("offsetof(nvmlProcessInfoV1.UsedGPUMemory) = %d, want 8", got)
	}
	if got := unsafe.Sizeof(nvmlProcessInfoV2{}); got != 24 {
		t.Fatalf("sizeof(nvmlProcessInfoV2) = %d, want 24", got)
	}
	if got := unsafe.Offsetof(nvmlProcessInfoV2{}.UsedGPUMemory); got != 8 {
		t.Fatalf("offsetof(nvmlProcessInfoV2.UsedGPUMemory) = %d, want 8", got)
	}
	if got := unsafe.Offsetof(nvmlProcessInfoV2{}.GPUInstanceID); got != 16 {
		t.Fatalf("offsetof(nvmlProcessInfoV2.GPUInstanceID) = %d, want 16", got)
	}
	if got := unsafe.Offsetof(nvmlProcessInfoV2{}.ComputeInstanceID); got != 20 {
		t.Fatalf("offsetof(nvmlProcessInfoV2.ComputeInstanceID) = %d, want 20", got)
	}
}

func TestRuntimePIDsWindows(t *testing.T) {
	if got := runtimePIDs(0); got != nil {
		t.Fatalf("runtimePIDs(0) = %v, want nil", got)
	}
	self := os.Getpid()
	got := runtimePIDs(self)
	if !got[self] {
		t.Fatalf("runtimePIDs(%d) missing self: %v", self, got)
	}
}

func TestWinNVMLSampleLive(t *testing.T) {
	if err := nvmlInit(); err != nil {
		t.Skipf("NVML unavailable on this Windows host: %v", err)
	}
	resp := sampleMetrics(os.Getpid())
	if !resp.Available {
		t.Fatalf("sampleMetrics unavailable: vendor=%q reason=%q", resp.Vendor, resp.Reason)
	}
	if resp.Vendor != vendorNvidia {
		t.Fatalf("vendor = %q, want %q", resp.Vendor, vendorNvidia)
	}
	if len(resp.GPUs) == 0 {
		t.Fatalf("expected at least one NVIDIA GPU")
	}
	for _, gpu := range resp.GPUs {
		if gpu.Name == "" {
			t.Errorf("gpu %d has empty name", gpu.Index)
		}
		if gpu.MemoryTotalBytes == 0 {
			t.Errorf("gpu %d has zero total memory", gpu.Index)
		}
		if gpu.MemoryUsedBytes > gpu.MemoryTotalBytes {
			t.Errorf("gpu %d used %d > total %d", gpu.Index, gpu.MemoryUsedBytes, gpu.MemoryTotalBytes)
		}
		if gpu.UtilizationPercent < 0 || gpu.UtilizationPercent > 100 {
			t.Errorf("gpu %d invalid utilization %d%%", gpu.Index, gpu.UtilizationPercent)
		}
		t.Logf("GPU[%d] %s | VRAM %d / %d MiB | Util %d%% | Temp %v C | Power %v W | OwnMem %v MiB",
			gpu.Index, gpu.Name,
			gpu.MemoryUsedBytes>>20, gpu.MemoryTotalBytes>>20,
			gpu.UtilizationPercent,
			derefInt(gpu.TemperatureC), derefInt(gpu.PowerWatts), derefUint64MiB(gpu.OwnMemoryBytes))
	}
}

func derefInt(p *int) any {
	if p == nil {
		return "n/a"
	}
	return *p
}

func derefUint64MiB(p *uint64) any {
	if p == nil {
		return "n/a"
	}
	return *p >> 20
}

//go:build windows

package main

// Native Windows NVML sampling via pure-Go syscall.LoadDLL("nvml.dll") (§5.7).
// No cgo or CUDA SDK is needed at build time, and the binary still runs cleanly
// on machines without NVIDIA drivers (returning available=false with a concrete
// reason). Indexes are NVML physical indexes matching CUDA_VISIBLE_DEVICES.

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"unsafe"
)

// Exact x64 C ABI layouts from NVIDIA nvml.h.
type nvmlMemory struct {
	Total uint64
	Free  uint64
	Used  uint64
}

type nvmlUtilization struct {
	GPU    uint32
	Memory uint32
}

type nvmlProcessInfoV1 struct {
	PID           uint32
	_             uint32 // 8-byte alignment padding before unsigned long long
	UsedGPUMemory uint64
}

type nvmlProcessInfoV2 struct {
	PID               uint32
	_                 uint32 // 8-byte alignment padding before unsigned long long
	UsedGPUMemory     uint64
	GPUInstanceID     uint32
	ComputeInstanceID uint32
}

type winNVML struct {
	dll          *syscall.DLL
	initV2       *syscall.Proc
	getCountV2   *syscall.Proc
	getHandleV2  *syscall.Proc
	getName      *syscall.Proc
	getMemory    *syscall.Proc
	getUtil      *syscall.Proc
	getTemp      *syscall.Proc
	getPower     *syscall.Proc
	getProcsV3   *syscall.Proc
	getProcsV2   *syscall.Proc
	getProcsV1   *syscall.Proc
}

var (
	winNVMLOnce sync.Once
	winNVMLAPI  *winNVML
	winNVMLErr  error
)

func nvmlCandidatePaths() []string {
	paths := []string{"nvml.dll"}
	if pf := os.Getenv("ProgramFiles"); pf != "" {
		paths = append(paths, filepath.Join(pf, "NVIDIA Corporation", "NVSMI", "nvml.dll"))
	} else {
		paths = append(paths, `C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll`)
	}
	return paths
}

func loadWinNVML() (*winNVML, error) {
	var dll *syscall.DLL
	var lastErr error
	for _, p := range nvmlCandidatePaths() {
		d, err := syscall.LoadDLL(p)
		if err == nil {
			dll = d
			break
		}
		lastErr = err
	}
	if dll == nil {
		return nil, fmt.Errorf("NVML library not found (nvml.dll): %v", lastErr)
	}

	req := func(name string) (*syscall.Proc, error) {
		proc, err := dll.FindProc(name)
		if err != nil {
			return nil, fmt.Errorf("NVML symbol %s missing in nvml.dll: %v", name, err)
		}
		return proc, nil
	}

	api := &winNVML{dll: dll}
	var err error
	if api.initV2, err = req("nvmlInit_v2"); err != nil {
		return nil, err
	}
	if api.getCountV2, err = req("nvmlDeviceGetCount_v2"); err != nil {
		return nil, err
	}
	if api.getHandleV2, err = req("nvmlDeviceGetHandleByIndex_v2"); err != nil {
		return nil, err
	}
	if api.getName, err = req("nvmlDeviceGetName"); err != nil {
		return nil, err
	}
	if api.getMemory, err = req("nvmlDeviceGetMemoryInfo"); err != nil {
		return nil, err
	}
	if api.getUtil, err = req("nvmlDeviceGetUtilizationRates"); err != nil {
		return nil, err
	}
	if api.getTemp, err = req("nvmlDeviceGetTemperature"); err != nil {
		return nil, err
	}
	if api.getPower, err = req("nvmlDeviceGetPowerUsage"); err != nil {
		return nil, err
	}

	// Optional per-process memory attribution symbols (prefer newest ABI).
	api.getProcsV3, _ = dll.FindProc("nvmlDeviceGetComputeRunningProcesses_v3")
	api.getProcsV2, _ = dll.FindProc("nvmlDeviceGetComputeRunningProcesses_v2")
	api.getProcsV1, _ = dll.FindProc("nvmlDeviceGetComputeRunningProcesses")

	rc, _, _ := api.initV2.Call()
	if int(uint32(rc)) != nvmlReturnSuccess {
		return nil, fmt.Errorf("NVML init failed: %s", nvmlErrorString(int(uint32(rc))))
	}
	return api, nil
}

// nvmlInit loads nvml.dll and initializes NVML once for the process lifetime.
// NVML calls are documented thread-safe once initialized.
func nvmlInit() error {
	winNVMLOnce.Do(func() {
		winNVMLAPI, winNVMLErr = loadWinNVML()
	})
	return winNVMLErr
}

func nvmlSample(rootPID int) ([]gpuSample, error) {
	if err := nvmlInit(); err != nil {
		return nil, err
	}
	api := winNVMLAPI
	ours := runtimePIDs(rootPID)

	var count uint32
	rc, _, _ := api.getCountV2.Call(uintptr(unsafe.Pointer(&count)))
	if int(uint32(rc)) != nvmlReturnSuccess {
		return nil, fmt.Errorf("nvmlDeviceGetCount_v2: %s", nvmlErrorString(int(uint32(rc))))
	}

	gpus := make([]gpuSample, 0, int(count))
	for i := uint32(0); i < count; i++ {
		var dev uintptr
		rc, _, _ := api.getHandleV2.Call(uintptr(i), uintptr(unsafe.Pointer(&dev)))
		if int(uint32(rc)) != nvmlReturnSuccess {
			return nil, fmt.Errorf("nvmlDeviceGetHandleByIndex_v2: %s", nvmlErrorString(int(uint32(rc))))
		}

		gpu := gpuSample{Index: int(i)}

		var nameBuf [128]byte
		if r, _, _ := api.getName.Call(dev, uintptr(unsafe.Pointer(&nameBuf[0])), uintptr(len(nameBuf))); int(uint32(r)) == nvmlReturnSuccess {
			gpu.Name = cStringBytes(nameBuf[:])
		}

		var mem nvmlMemory
		if r, _, _ := api.getMemory.Call(dev, uintptr(unsafe.Pointer(&mem))); int(uint32(r)) == nvmlReturnSuccess {
			gpu.MemoryTotalBytes = mem.Total
			gpu.MemoryUsedBytes = mem.Used
		}

		var util nvmlUtilization
		if r, _, _ := api.getUtil.Call(dev, uintptr(unsafe.Pointer(&util))); int(uint32(r)) == nvmlReturnSuccess {
			gpu.UtilizationPercent = int(util.GPU)
		}

		// Optional sensors: NOT_SUPPORTED simply omits the field (§6.3).
		var temp uint32
		if r, _, _ := api.getTemp.Call(dev, nvmlTemperatureGPU, uintptr(unsafe.Pointer(&temp))); int(uint32(r)) == nvmlReturnSuccess {
			t := int(temp)
			gpu.TemperatureC = &t
		}

		var mw uint32
		if r, _, _ := api.getPower.Call(dev, uintptr(unsafe.Pointer(&mw))); int(uint32(r)) == nvmlReturnSuccess {
			p := int(mw) / 1000
			gpu.PowerWatts = &p
		}

		if len(ours) > 0 {
			if procs, ok := api.computeRunningProcesses(dev); ok {
				if own, ok := sumOwnMemory(procs, ours); ok {
					if own > gpu.MemoryUsedBytes {
						own = gpu.MemoryUsedBytes
					}
					gpu.OwnMemoryBytes = &own
				}
			}
		}
		gpus = append(gpus, gpu)
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("NVML reported zero devices")
	}
	return gpus, nil
}

func (api *winNVML) computeRunningProcesses(dev uintptr) ([]nvmlProcSample, bool) {
	const maxProcs = 128
	if proc := api.getProcsV3; proc != nil {
		return queryProcsV2(proc, dev, maxProcs)
	}
	if proc := api.getProcsV2; proc != nil {
		return queryProcsV2(proc, dev, maxProcs)
	}
	if proc := api.getProcsV1; proc != nil {
		return queryProcsV1(proc, dev, maxProcs)
	}
	return nil, false
}

func queryProcsV2(proc *syscall.Proc, dev uintptr, maxProcs uint32) ([]nvmlProcSample, bool) {
	count := maxProcs
	buf := make([]nvmlProcessInfoV2, maxProcs)
	rc, _, _ := proc.Call(dev, uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&buf[0])))
	code := int(uint32(rc))
	if code != nvmlReturnSuccess && code != nvmlReturnInsufficientSize {
		return nil, false
	}
	n := count
	if n > maxProcs {
		n = maxProcs
	}
	out := make([]nvmlProcSample, n)
	for i := uint32(0); i < n; i++ {
		out[i] = nvmlProcSample{PID: int(buf[i].PID), UsedBytes: buf[i].UsedGPUMemory}
	}
	return out, true
}

func queryProcsV1(proc *syscall.Proc, dev uintptr, maxProcs uint32) ([]nvmlProcSample, bool) {
	count := maxProcs
	buf := make([]nvmlProcessInfoV1, maxProcs)
	rc, _, _ := proc.Call(dev, uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&buf[0])))
	code := int(uint32(rc))
	if code != nvmlReturnSuccess && code != nvmlReturnInsufficientSize {
		return nil, false
	}
	n := count
	if n > maxProcs {
		n = maxProcs
	}
	out := make([]nvmlProcSample, n)
	for i := uint32(0); i < n; i++ {
		out[i] = nvmlProcSample{PID: int(buf[i].PID), UsedBytes: buf[i].UsedGPUMemory}
	}
	return out, true
}

// runtimePIDs lists root and all descendant PIDs via Toolhelp32 process snapshot.
func runtimePIDs(root int) map[int]bool {
	if root <= 0 {
		return nil
	}
	snap, err := syscall.CreateToolhelp32Snapshot(syscall.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return map[int]bool{root: true}
	}
	defer syscall.CloseHandle(snap)

	var entry syscall.ProcessEntry32
	entry.Size = uint32(unsafe.Sizeof(entry))
	if err := syscall.Process32First(snap, &entry); err != nil {
		return map[int]bool{root: true}
	}
	parents := make(map[int]int, 128)
	for {
		parents[int(entry.ProcessID)] = int(entry.ParentProcessID)
		if err := syscall.Process32Next(snap, &entry); err != nil {
			break
		}
	}
	return descendantPIDs(root, parents)
}

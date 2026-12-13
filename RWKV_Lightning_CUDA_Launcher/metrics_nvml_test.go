package main

import (
	"reflect"
	"testing"
)

func TestSumOwnMemory(t *testing.T) {
	ours := map[int]bool{100: true, 101: true}

	t.Run("sums only matching PIDs", func(t *testing.T) {
		procs := []nvmlProcSample{
			{PID: 50, UsedBytes: 1024},
			{PID: 100, UsedBytes: 2048},
			{PID: 101, UsedBytes: 4096},
			{PID: 200, UsedBytes: nvmlValueNotAvailable}, // unrelated process unavailable must not poison ours
		}
		got, ok := sumOwnMemory(procs, ours)
		if !ok || got != 6144 {
			t.Fatalf("sumOwnMemory = (%d, %v), want (6144, true)", got, ok)
		}
	})

	t.Run("no matching PIDs on card returns zero valid", func(t *testing.T) {
		procs := []nvmlProcSample{{PID: 50, UsedBytes: 1024}}
		got, ok := sumOwnMemory(procs, ours)
		if !ok || got != 0 {
			t.Fatalf("sumOwnMemory = (%d, %v), want (0, true)", got, ok)
		}
	})

	t.Run("unavailable on matching PID omits own_memory_bytes", func(t *testing.T) {
		procs := []nvmlProcSample{
			{PID: 100, UsedBytes: 2048},
			{PID: 101, UsedBytes: nvmlValueNotAvailable},
		}
		if got, ok := sumOwnMemory(procs, ours); ok || got != 0 {
			t.Fatalf("sumOwnMemory = (%d, %v), want (0, false)", got, ok)
		}
	})
}

func TestDescendantPIDs(t *testing.T) {
	if got := descendantPIDs(0, map[int]int{2: 1}); got != nil {
		t.Fatalf("root=0 got %v, want nil", got)
	}
	parents := map[int]int{
		10: 1,
		20: 10,
		21: 10,
		30: 20,
		40: 99,
		50: 51, // cycle unrelated to root
		51: 50,
		60: 60, // self-parent edge case
	}
	got := descendantPIDs(10, parents)
	want := map[int]bool{10: true, 20: true, 21: true, 30: true}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("descendantPIDs = %v, want %v", got, want)
	}
}

func TestCStringBytes(t *testing.T) {
	if got := cStringBytes([]byte{'R', 'T', 'X', 0, 'X'}); got != "RTX" {
		t.Fatalf("got %q, want %q", got, "RTX")
	}
	if got := cStringBytes([]byte("GPU")); got != "GPU" {
		t.Fatalf("got %q, want %q", got, "GPU")
	}
	if got := cStringBytes([]byte{0}); got != "" {
		t.Fatalf("got %q, want empty", got)
	}
}

func TestNVMLErrorString(t *testing.T) {
	if got := nvmlErrorString(0); got != "success" {
		t.Fatalf("rc=0: %q", got)
	}
	if got := nvmlErrorString(9); got != "driver not loaded" {
		t.Fatalf("rc=9: %q", got)
	}
	if got := nvmlErrorString(999); got != "error 999" {
		t.Fatalf("rc=999: %q", got)
	}
}

package main

import (
	"fmt"
	"runtime"
	"syscall"
	"unsafe"
)

// Raw Linux syscalls keep the module at zero external deps (x/sys/unix
// would work too).
var (
	sysSchedSetaffinity uintptr
	sysSchedGetaffinity uintptr
)

func init() {
	// per-arch syscall numbers (get = set + 1 on both):
	switch runtime.GOARCH {
	case "amd64":
		sysSchedSetaffinity, sysSchedGetaffinity = 203, 204
	case "arm64":
		sysSchedSetaffinity, sysSchedGetaffinity = 122, 123
	default:
		// leave both 0: affinity helpers fail clearly if ever used
	}
}

// cpuMask is a struct cpumask sized for up to 1024 cpus.
const cpuMaskWords = 1024 / 64

type cpuMask [cpuMaskWords]uint64

func (m *cpuMask) set(cpu int) { m[cpu/64] |= 1 << (cpu % 64) }

func (m *cpuMask) list() []int {
	var out []int
	for cpu := 0; cpu < cpuMaskWords*64; cpu++ {
		if m[cpu/64]&(1<<(cpu%64)) != 0 {
			out = append(out, cpu)
		}
	}
	return out
}

// getAffinity returns the calling thread's cpu mask.
func getAffinity() (cpuMask, error) {
	var m cpuMask
	if sysSchedGetaffinity == 0 {
		return m, fmt.Errorf("unsupported architecture %s", runtime.GOARCH)
	}
	// sched_getaffinity(pid_t pid, unsigned int len, unsigned long *mask):
	// the raw syscall returns the number of bytes it wrote, not 0
	_, _, e := syscall.Syscall6(sysSchedGetaffinity, 0,
		uintptr(cpuMaskWords*8), uintptr(unsafe.Pointer(&m[0])), 0, 0, 0)
	if e != 0 {
		return m, e
	}
	return m, nil
}

// setAffinity restricts the calling thread to the cpus in m.
func setAffinity(m *cpuMask) error {
	if sysSchedSetaffinity == 0 {
		return fmt.Errorf("unsupported architecture %s", runtime.GOARCH)
	}
	_, _, e := syscall.Syscall6(sysSchedSetaffinity, 0,
		uintptr(cpuMaskWords*8), uintptr(unsafe.Pointer(&m[0])), 0, 0, 0)
	if e != 0 {
		return e
	}
	return nil
}

// withAffinity runs fn with the calling goroutine pinned to cpus.
// Child processes spawned inside fn inherit the affinity at execve,
// so bench and server runs are restricted without any taskset wrapper.
// The thread's previous mask is restored when fn returns, so the pin
// never leaks to later children spawned from the same OS thread.
func withAffinity(cpus []int, fn func() error) (err error) {
	if len(cpus) == 0 {
		return fn()
	}
	if sysSchedSetaffinity == 0 {
		return fmt.Errorf("pin-cpus: unsupported architecture %s", runtime.GOARCH)
	}
	var want cpuMask
	for _, c := range cpus {
		if c < 0 || c >= cpuMaskWords*64 {
			return fmt.Errorf("pin-cpus: cpu %d out of range", c)
		}
		want.set(c)
	}

	// affinity is per thread: stay on this one until it is restored
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	old, err := getAffinity()
	if err != nil {
		return fmt.Errorf("sched_getaffinity: %w", err)
	}
	if err := setAffinity(&want); err != nil {
		return fmt.Errorf("sched_setaffinity: %w", err)
	}
	defer func() {
		if rerr := setAffinity(&old); rerr != nil && err == nil {
			err = fmt.Errorf("restoring affinity: %w", rerr)
		}
	}()
	return fn()
}

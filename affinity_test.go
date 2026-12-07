package main

import (
	"errors"
	"os/exec"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

// childAllowedCPUs spawns a child on the current thread and returns the
// cpu list it reports for itself.
func childAllowedCPUs(t *testing.T) string {
	t.Helper()
	out, err := exec.Command("cat", "/proc/self/status").Output()
	if err != nil {
		t.Skipf("cannot inspect a child process: %v", err)
	}
	for _, line := range strings.Split(string(out), "\n") {
		if v, ok := strings.CutPrefix(line, "Cpus_allowed_list:"); ok {
			return strings.TrimSpace(v)
		}
	}
	t.Skip("no Cpus_allowed_list in /proc/self/status")
	return ""
}

func TestWithAffinityPinsChildrenAndRestores(t *testing.T) {
	// affinity is per thread: keep this goroutine on one for the whole test
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	orig, err := getAffinity()
	if err != nil {
		t.Skipf("sched_getaffinity unavailable: %v", err)
	}
	cpus := orig.list()
	if len(cpus) < 2 {
		t.Skip("need at least two allowed cpus")
	}
	if err := setAffinity(&orig); err != nil {
		t.Skipf("sched_setaffinity unavailable: %v", err)
	}
	before := childAllowedCPUs(t)

	var inside []int
	var childInside string
	err = withAffinity(cpus[:1], func() error {
		m, err := getAffinity()
		inside = m.list()
		childInside = childAllowedCPUs(t)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(inside, cpus[:1]) {
		t.Errorf("inside fn the thread has %v, want %v", inside, cpus[:1])
	}
	if childInside != strconv.Itoa(cpus[0]) {
		t.Errorf("a child spawned inside inherits the pin: got %q, want cpu %d", childInside, cpus[0])
	}

	// the regression: the mask must be back to the original afterwards
	after, err := getAffinity()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(after.list(), cpus) {
		t.Errorf("affinity not restored: have %v, want %v", after.list(), cpus)
	}
	if got := childAllowedCPUs(t); got != before {
		t.Errorf("a child spawned afterwards sees %q, want the original %q", got, before)
	}
}

func TestWithAffinityRestoresWhenFnFails(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	orig, err := getAffinity()
	if err != nil || len(orig.list()) < 2 {
		t.Skip("need affinity support and two cpus")
	}
	boom := errors.New("boom")
	if err := withAffinity(orig.list()[:1], func() error { return boom }); err != boom {
		t.Errorf("fn's error must be returned as is: %v", err)
	}
	after, _ := getAffinity()
	if !reflect.DeepEqual(after.list(), orig.list()) {
		t.Errorf("affinity not restored after a failing fn: %v", after.list())
	}
}

func TestWithAffinityEdgeCases(t *testing.T) {
	ran := false
	if err := withAffinity(nil, func() error { ran = true; return nil }); err != nil || !ran {
		t.Errorf("no cpus means just run fn: %v %v", err, ran)
	}
	ran = false
	if err := withAffinity([]int{-1}, func() error { ran = true; return nil }); err == nil || ran {
		t.Errorf("a negative cpu must be rejected before running: %v %v", err, ran)
	}
	if err := withAffinity([]int{4096}, func() error { ran = true; return nil }); err == nil || ran {
		t.Errorf("an out-of-range cpu must be rejected before running: %v %v", err, ran)
	}
}

func TestCPUMask(t *testing.T) {
	var m cpuMask
	for _, c := range []int{0, 5, 63, 64, 1023} {
		m.set(c)
	}
	if got := m.list(); !reflect.DeepEqual(got, []int{0, 5, 63, 64, 1023}) {
		t.Errorf("list = %v", got)
	}
}

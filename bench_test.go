package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

func TestAutoStall(t *testing.T) {
	if got := autoStall(nil); got != 30*time.Minute {
		t.Errorf("no depths: %v", got)
	}
	// 65536 tokens at 15 t/s = 72.8 min on top of the 30 minute floor
	got := autoStall([]int{1024, 65536, 4096})
	if got < 100*time.Minute || got > 105*time.Minute {
		t.Errorf("65536 deep: %v", got)
	}
	if autoStall([]int{262144}) <= autoStall([]int{65536}) {
		t.Error("a deeper bench must be given more time")
	}
	// the limit has to clear Qwen's real silence: 65k prefill at ~45 t/s is 24 minutes
	if autoStall([]int{65536}) < 24*time.Minute*2 {
		t.Error("the limit must be well above the longest legitimate silence")
	}
}

func TestParseStall(t *testing.T) {
	depths := []int{65536}
	for in, want := range map[string]time.Duration{
		"auto": autoStall(depths), "": autoStall(depths), "AUTO": autoStall(depths),
		"off": 0, "0": 0, "none": 0,
		"90m": 90 * time.Minute, "5s": 5 * time.Second,
	} {
		got, err := parseStall(in, depths)
		if err != nil || got != want {
			t.Errorf("parseStall(%q) = %v, %v; want %v", in, got, err, want)
		}
	}
	for _, bad := range []string{"soon", "-5m", "12"} {
		if _, err := parseStall(bad, depths); err == nil {
			t.Errorf("parseStall(%q) should fail", bad)
		}
	}
}

func TestWatchStallFiresWhenTheLogGoesSilent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bench.log")
	os.WriteFile(path, []byte("marker 1\n"), 0644)
	var fired atomic.Int32
	done := make(chan struct{})
	go func() {
		watchStall(context.Background(), path, 150*time.Millisecond, 10*time.Millisecond, func() { fired.Add(1) })
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the watchdog never fired on a silent log")
	}
	if fired.Load() != 1 {
		t.Errorf("fired %d times, want exactly once", fired.Load())
	}
}

func TestWatchStallLeavesAGrowingLogAlone(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bench.log")
	os.WriteFile(path, []byte("x\n"), 0644)
	ctx, cancel := context.WithCancel(context.Background())
	var fired atomic.Int32
	done := make(chan struct{})
	go func() {
		watchStall(ctx, path, 200*time.Millisecond, 10*time.Millisecond, func() { fired.Add(1) })
		close(done)
	}()
	// keep writing for well over the limit: each write is progress
	f, _ := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0644)
	defer f.Close()
	for i := 0; i < 30; i++ {
		f.WriteString("progress\n")
		time.Sleep(30 * time.Millisecond)
	}
	if fired.Load() != 0 {
		t.Fatal("a log that keeps growing was declared stalled")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the watcher did not stop when its context was cancelled")
	}
	if fired.Load() != 0 {
		t.Error("cancelling is not a stall")
	}
}

func hangingBenchConfig(t *testing.T) (*Config, string) {
	t.Helper()
	cfg, err := parseConfigString(fmt.Sprintf("model = %s\n[tier1]\ndepths = 1000\npp = 64\ngen = 8\nrepeats = 1\n[base]\nthreads = 4\n", newTestModel(t)))
	if err != nil {
		t.Fatal(err)
	}
	return cfg, t.TempDir()
}

func TestRunTier1KillsAStalledBench(t *testing.T) {
	bin, log := fakeBin(t)
	t.Setenv("FAKE_BENCH_HANG", "1")
	cfg, dir := hangingBenchConfig(t)

	start := time.Now()
	// the 20s timeout is a backstop: a broken watchdog must fail fast, not hang the suite
	rows, _, err := runTier1(context.Background(), cfg, &cfg.Candidates[0], bin, dir, nil, 20*time.Second, 300*time.Millisecond, nil)
	if err == nil || !strings.Contains(err.Error(), "stalled") {
		t.Fatalf("err = %v, want a stall error", err)
	}
	if len(rows) != 0 {
		t.Errorf("rows = %v", rows)
	}
	if d := time.Since(start); d > 20*time.Second {
		t.Errorf("took %v to notice; the point is not waiting for the timeout", d)
	}
	if !strings.Contains(err.Error(), "tier1-base.log") {
		t.Errorf("the error should point at the log: %v", err)
	}

	// the bench process is gone, not left holding the GPU
	var pid int
	for _, l := range fakeLogLines(t, log, "bench-pid ") {
		pid, _ = strconv.Atoi(strings.TrimPrefix(l, "bench-pid "))
	}
	if pid == 0 {
		t.Fatal("the fake bench never logged its pid")
	}
	gone := false
	for i := 0; i < 100 && !gone; i++ {
		gone = syscall.Kill(pid, 0) == syscall.ESRCH
		if !gone {
			time.Sleep(50 * time.Millisecond)
		}
	}
	if !gone {
		t.Errorf("bench process %d survived the stall kill", pid)
	}
}

func TestRunTier1StallWatchdogCanBeDisabled(t *testing.T) {
	bin, _ := fakeBin(t)
	cfg, dir := hangingBenchConfig(t)
	// a healthy bench, with the watchdog off (0): nothing changes
	rows, _, err := runTier1(context.Background(), cfg, &cfg.Candidates[0], bin, dir, nil, time.Hour, 0, nil)
	if err != nil || len(rows) != 1 || rows[0].Depth != 1000 {
		t.Errorf("rows = %+v, err = %v", rows, err)
	}
}

func TestRunRecordsAStalledBenchAndMovesOn(t *testing.T) {
	f := newRunFixture(t)
	t.Setenv("FAKE_BENCH_HANG", "1")
	out, err := f.run("-t1-stall", "300ms", "-t1-timeout", "20s")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	cr := f.load()
	if len(cr.T1) != 0 {
		t.Errorf("a stalled bench produced rows: %+v", cr.T1)
	}
	if len(cr.Errors) != 1 || !strings.HasPrefix(cr.Errors[0], "tier1: llama bench stalled") {
		t.Errorf("errors = %v", cr.Errors)
	}
	// tier 2 still ran: one stalled bench does not end the sweep
	if len(cr.T2) != 1 || cr.T2[0].TG != 15 {
		t.Errorf("tier2 = %+v", cr.T2)
	}

	if _, err := f.run("-t1-stall", "bogus"); err == nil || !strings.Contains(err.Error(), "-t1-stall") {
		t.Errorf("a bad -t1-stall must be rejected up front: %v", err)
	}
}

// Each tier-1 row records the shader clock its tg test ended at, read from the
// GPU while llama-bench runs and dated by its progress markers: the fake
// bench sets 1000+100k MHz as test k starts, so the pp and tg tests at the
// first depth (tests 1 and 2) end at 1100 and 1200 MHz, and the second
// depth's (3 and 4) at 1300 and 1400.
func TestRunTier1RecordsTheClockEachDepthEndedAt(t *testing.T) {
	bin, _ := fakeBin(t)
	gpuFixture(t, 900, "50000")
	t.Setenv("FAKE_BENCH_CLOCKS", filepath.Join(gpuSysRoot, "card1", "device", "pp_dpm_sclk"))
	cfg, err := parseConfigString(fmt.Sprintf("model = %s\n[tier1]\ndepths = 1000, 4000\npp = 64\ngen = 8\nrepeats = 1\n[base]\nthreads = 4\n", newTestModel(t)))
	if err != nil {
		t.Fatal(err)
	}
	rows, _, err := runTier1(context.Background(), cfg, &cfg.Candidates[0], bin, t.TempDir(), nil, time.Minute, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	got := map[int]int{}
	for _, r := range rows {
		got[r.Depth] = r.GPUMHz
	}
	if want := map[int]int{1000: 1200, 4000: 1400}; !reflect.DeepEqual(got, want) {
		t.Errorf("clocks by depth = %v, want %v", got, want)
	}
	if rows[0].GPUTempC != 50 {
		t.Errorf("temperature = %d", rows[0].GPUTempC)
	}

	// a resume measures a subset: the clocks follow the depths asked for
	rows, _, err = runTier1(context.Background(), cfg, &cfg.Candidates[0], bin, t.TempDir(), []int{4000}, time.Minute, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 || rows[0].GPUMHz != 1200 {
		t.Errorf("one depth: %+v, want its tg test (test 2) at 1200", rows)
	}
}

// Without a GPU that exposes a clock (another vendor, no sysfs) a tier-1 row
// has none, and nothing fails.
func TestRunTier1WithoutAGPUClockRecordsNone(t *testing.T) {
	bin, _ := fakeBin(t)
	cfg, dir := hangingBenchConfig(t)
	rows, _, err := runTier1(context.Background(), cfg, &cfg.Candidates[0], bin, dir, nil, time.Minute, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rows {
		if r.GPUMHz != 0 || r.GPUTempC != 0 {
			t.Errorf("row %+v has a clock", r)
		}
	}
}

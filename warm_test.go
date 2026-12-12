package main

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// the power traces below are from the HX 370 box (Inkling-2, back-to-back
// 15k-token requests, one reading every 2 s): idle, ~2-4 minutes at 45 W,
// a ramp down, then 28 W for good.

func trace(parts ...[]float64) []float64 {
	var out []float64
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

func rep(w float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = w
	}
	return out
}

// settlerAt2s builds a settler for 2 s readings and a 30 s window.
func settlerAt2s(t *testing.T, learned float64) *settler {
	t.Helper()
	oldPoll, oldWin := gpuPoll, warmWindow
	gpuPoll, warmWindow = 2*time.Second, 30*time.Second
	t.Cleanup(func() { gpuPoll, warmWindow = oldPoll, oldWin })
	return newSettler(learned)
}

// feed returns the index of the first reading at which the settler says so, or -1.
func feed(s *settler, ws []float64) int {
	for i, w := range ws {
		if s.add(w) {
			return i
		}
	}
	return -1
}

func TestSettlerWaitsOutTheBoostThenStops(t *testing.T) {
	boostEnds := 6 + 110 // idle, then 220 s at 45 W
	ws := trace(rep(6, 6), rep(45, 110), []float64{36, 32, 30, 29}, rep(28, 40))
	got := feed(settlerAt2s(t, 0), ws)
	if got < 0 {
		t.Fatal("never settled, though power sat at 28 W for 80 s")
	}
	if got < boostEnds {
		t.Errorf("settled at reading %d, inside the boost (ends at %d)", got, boostEnds)
	}
	// 4 ramp readings plus a full 30 s window of 28 W
	if want := boostEnds + 4 + 15; got > want+2 {
		t.Errorf("settled at reading %d, late (expected about %d)", got, want)
	}
}

func TestSettlerSeesNoSettlingInASteadyBoost(t *testing.T) {
	// 45 W for 4 minutes is steady, but it is the peak: not settled
	if got := feed(settlerAt2s(t, 0), trace(rep(6, 5), rep(45, 120))); got != -1 {
		t.Errorf("settled at %d on a plateau at the peak", got)
	}
}

func TestSettlerIgnoresPowerThatIsStillMoving(t *testing.T) {
	// the 36 -> 29 W ramp is below the peak but not steady
	ramp := []float64{44, 40, 38, 36, 34, 33, 32, 31, 30.5, 30, 29.5, 29, 28.6, 28.3, 28.1}
	if got := feed(settlerAt2s(t, 0), trace(rep(45, 40), ramp)); got != -1 {
		t.Errorf("settled at %d while the ramp was still moving", got)
	}
}

func TestSettlerWithALearnedLevelStopsWhereItSettledBefore(t *testing.T) {
	// a restart earned back ~20 s of boost: after that, flat 28 W
	ws := trace(rep(28, 3), rep(40, 10), []float64{34, 30}, rep(28, 30))
	got := feed(settlerAt2s(t, 28), ws)
	if got < 3+10 || got < 0 {
		t.Errorf("settled at %d (boost residue ends at 15)", got)
	}
	// already depleted (candidate ran straight after another): no need to wait for a drop that will not come
	if got := feed(settlerAt2s(t, 28), rep(28, 30)); got != 14 {
		t.Errorf("flat at the learned level settled at %d, want 14 (a full window)", got)
	}
	// without the learned level the same flat trace is indistinguishable from a boost plateau
	if got := feed(settlerAt2s(t, 0), rep(28, 30)); got != -1 {
		t.Errorf("flat trace settled at %d with nothing learned", got)
	}
	// idle is not the learned level
	if got := feed(settlerAt2s(t, 28), rep(6, 30)); got != -1 {
		t.Errorf("an idle GPU settled at %d", got)
	}
}

func TestParseWarm(t *testing.T) {
	if d, err := parseWarm("auto"); err != nil || d != 0 {
		t.Errorf("auto with no GPU power = %v, %v; want off", d, err)
	}
	for in, want := range map[string]time.Duration{"off": 0, "0": 0, "8m": 8 * time.Minute, "90s": 90 * time.Second} {
		if d, err := parseWarm(in); err != nil || d != want {
			t.Errorf("parseWarm(%q) = %v, %v; want %v", in, d, err, want)
		}
	}
	for _, in := range []string{"soon", "-5m"} {
		if _, err := parseWarm(in); err == nil {
			t.Errorf("parseWarm(%q): want an error", in)
		}
	}
	setGPUPower(t, 28)
	if d, err := parseWarm("auto"); err != nil || d != warmAuto {
		t.Errorf("auto on a GPU that reports power = %v, %v; want %v", d, err, warmAuto)
	}
}

// setGPUPower points the fake sysfs at a GPU drawing w watts and returns a
// setter for later readings.
func setGPUPower(t *testing.T, w float64) func(w float64) {
	t.Helper()
	gpuFixture(t, 2500, "55000")
	p := filepath.Join(gpuSysRoot, "card1", "device", "hwmon", "hwmon3", "power1_average")
	set := func(w float64) {
		if err := os.WriteFile(p, []byte(strconv.Itoa(int(w*1e6))+"\n"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	set(w)
	return set
}

func TestReadGPUReportsPower(t *testing.T) {
	setGPUPower(t, 44.8)
	if got := readGPU(); got.PowerW < 44.7 || got.PowerW > 44.9 || got.MHz != 2500 {
		t.Errorf("readGPU = %+v", got)
	}
}

// fastWarm shrinks the warm-up's clock so a test takes a fraction of a second.
func fastWarm(t *testing.T) {
	t.Helper()
	oldWin, oldMin := warmWindow, warmMin
	warmWindow, warmMin = 100*time.Millisecond, 50*time.Millisecond // gpuPoll is 10ms in tests
	t.Cleanup(func() { warmWindow, warmMin = oldWin, oldMin })
}

func TestWarmRunLoadsUntilPowerSettlesAndLearnsTheLevel(t *testing.T) {
	fastWarm(t)
	set := setGPUPower(t, 45)
	time.AfterFunc(300*time.Millisecond, func() { set(28) })

	var loading, stopped atomic.Bool
	w := &gpuWarm{Max: 5 * time.Second}
	start := time.Now()
	out := captureStdout(t, func() {
		w.run(context.Background(), "c", func(stop context.Context) error {
			loading.Store(true)
			<-stop.Done()
			stopped.Store(true)
			return nil
		})
	})
	took := time.Since(start)
	if !loading.Load() || !stopped.Load() {
		t.Errorf("load started=%v stopped=%v", loading.Load(), stopped.Load())
	}
	if took < 300*time.Millisecond || took > 2*time.Second {
		t.Errorf("warm-up took %v: it must outlast the boost (300ms) and stop soon after", took)
	}
	if w.learned < 27 || w.learned > 29 {
		t.Errorf("learned %.1f W, want ~28", w.learned)
	}
	if !strings.Contains(out, "peak 45 W, settled at 28 W") {
		t.Errorf("output = %q", out)
	}

	// the next warm-up knows where to stop, and the GPU is already there
	set(28)
	start = time.Now()
	captureStdout(t, func() {
		w.run(context.Background(), "c", func(stop context.Context) error { <-stop.Done(); return nil })
	})
	if took := time.Since(start); took > 500*time.Millisecond {
		t.Errorf("second warm-up took %v, want about the minimum", took)
	}
}

func TestWarmRunStopsAtTheCapWhenPowerNeverDrops(t *testing.T) {
	fastWarm(t)
	setGPUPower(t, 45)
	w := &gpuWarm{Max: 400 * time.Millisecond}
	start := time.Now()
	out := captureStdout(t, func() {
		w.run(context.Background(), "c", func(stop context.Context) error { <-stop.Done(); return nil })
	})
	if took := time.Since(start); took < 400*time.Millisecond || took > 2*time.Second {
		t.Errorf("took %v, want the 400ms cap", took)
	}
	if !strings.Contains(out, "no drop seen") || w.learned < 44 {
		t.Errorf("learned %.1f, output %q", w.learned, out)
	}
	// hardware with no boost: the second warm-up does not pay the cap again
	w.Max = 5 * time.Second
	start = time.Now()
	captureStdout(t, func() {
		w.run(context.Background(), "c", func(stop context.Context) error { <-stop.Done(); return nil })
	})
	if took := time.Since(start); took > time.Second {
		t.Errorf("second warm-up took %v, it should have stopped at the learned level", took)
	}
}

func TestWarmRunWithoutAGPUOrWithAFailingLoad(t *testing.T) {
	var ran atomic.Bool
	load := func(stop context.Context) error { ran.Store(true); <-stop.Done(); return nil }

	// nil policy, zero cap, no power reading: the load never starts
	(*gpuWarm)(nil).run(context.Background(), "c", load)
	(&gpuWarm{}).run(context.Background(), "c", load)
	(&gpuWarm{Max: time.Second}).run(context.Background(), "c", load) // hermetic: no sysfs
	if ran.Load() {
		t.Fatal("load ran with warm-up off or no power readings")
	}

	// a load that fails ends the warm-up at once and says so
	fastWarm(t)
	setGPUPower(t, 45)
	w := &gpuWarm{Max: 5 * time.Second}
	start := time.Now()
	out := captureStdout(t, func() {
		w.run(context.Background(), "c", func(context.Context) error { return os.ErrNotExist })
	})
	if time.Since(start) > time.Second || !strings.Contains(out, "load failed") || w.learned != 0 {
		t.Errorf("took %v, learned %v, output %q", time.Since(start), w.learned, out)
	}

	// an interrupted sweep does not wait out the warm-up
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(80*time.Millisecond, cancel)
	start = time.Now()
	captureStdout(t, func() { w.run(ctx, "c", func(stop context.Context) error { <-stop.Done(); return nil }) })
	if time.Since(start) > time.Second {
		t.Errorf("cancel took %v to stop the warm-up", time.Since(start))
	}
}

// the whole path against the fake llama: both tiers warm, the throwaway
// requests never reach the results, and the measured rows are unchanged.
func TestRunWarmsTheGPUBeforeBothTiers(t *testing.T) {
	fastWarm(t)
	set := setGPUPower(t, 45)
	time.AfterFunc(120*time.Millisecond, func() { set(28) })
	f := newRunFixture(t)
	out, err := f.run("-gpu-warm", "5s")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if n := strings.Count(out, "GPU warm-up:"); n != 2 {
		t.Errorf("warm-up lines = %d, want one per tier\n%s", n, out)
	}
	if got := f.count("bench"); got != 2 {
		t.Errorf("bench processes = %d, want the warm-up and the measurement", got)
	}
	cr := f.load()
	if len(cr.T1) != 1 || cr.T1[0].TG != 53 || len(cr.T2) != 1 || cr.T2[0].TG != 15 || cr.T2[0].Repeats != 2 {
		t.Errorf("results changed by the warm-up: t1 %+v t2 %+v", cr.T1, cr.T2)
	}
	// throwaway prompts are numbered apart from the depth indexes (1001+)
	warm := 0
	for _, l := range fakeLogLines(t, f.log, "completion") {
		if strings.Contains(l, "depth-index=100") {
			warm++
		}
	}
	if warm == 0 {
		t.Error("no throwaway prefills reached the server")
	}
	// ... and they come before the measured depth
	lines := fakeLogLines(t, f.log, "completion")
	last := lines[len(lines)-1]
	if strings.Contains(last, "depth-index=100") {
		t.Errorf("the last request was a warm-up: %s", last)
	}
}

func TestRunWithGPUWarmOffMakesNoExtraRequests(t *testing.T) {
	setGPUPower(t, 45)
	f := newRunFixture(t)
	if out, err := f.run("-gpu-warm", "off"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got := f.count("bench"); got != 1 {
		t.Errorf("bench processes = %d, want 1", got)
	}
	if got := f.count("completion"); got != 3 {
		t.Errorf("completions = %d, want warmup + 2 repeats", got)
	}
}

func TestRunRejectsABadGPUWarm(t *testing.T) {
	f := newRunFixture(t)
	if _, err := f.run("-gpu-warm", "whenever"); err == nil || !strings.Contains(err.Error(), "-gpu-warm") {
		t.Errorf("err = %v", err)
	}
}

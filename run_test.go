package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// runFixture is a sweep against the fake llama: one candidate, one tier-1
// depth, one tier-2 depth measured with two repeats.
type runFixture struct {
	t       *testing.T
	bin     string
	log     string
	model   string
	dir     string
	cfgPath string
	threads int
	t2      string // tier-2 depths line
}

func newRunFixture(t *testing.T) *runFixture {
	bin, log := fakeBin(t)
	f := &runFixture{
		t: t, bin: bin, log: log, model: newTestModel(t),
		dir: filepath.Join(t.TempDir(), "run"), cfgPath: filepath.Join(t.TempDir(), "sweep.ini"),
		threads: 4, t2: "2048",
	}
	f.writeConfig()
	return f
}

func (f *runFixture) writeConfig() {
	f.t.Helper()
	writeFile(f.t, f.cfgPath, []byte(fmt.Sprintf(`
model = %s
ctx-size = 4096

[tier1]
depths = 1000
pp = 64
gen = 8
repeats = 1

[tier2]
depths = %s
gen = 8
repeats = 2
warmup = true

[base]
threads = %d
flash-attn = true
`, f.model, f.t2, f.threads)))
}

func (f *runFixture) run(extra ...string) (string, error) {
	f.t.Helper()
	args := append([]string{"-config", f.cfgPath, "-dir", f.dir, "-llama-bin", f.bin}, extra...)
	var err error
	out := captureStdout(f.t, func() { err = cmdRun(args) })
	return out, err
}

func (f *runFixture) load() *CandidateResult {
	f.t.Helper()
	m, err := loadRun(f.dir)
	if err != nil {
		f.t.Fatal(err)
	}
	cr := m.result("base")
	if cr == nil {
		f.t.Fatalf("no result for base in %+v", m)
	}
	return cr
}

func (f *runFixture) count(prefix string) int { return len(fakeLogLines(f.t, f.log, prefix)) }

func TestRunMeasuresAndAveragesTierTwoRepeats(t *testing.T) {
	f := newRunFixture(t)
	if out, err := f.run(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	cr := f.load()

	// tier 1: the fake reports pp = 1000 - d/100 and tg = 50 + threads - d/1000
	if len(cr.T1) != 1 || cr.T1[0].Depth != 1000 || cr.T1[0].PP != 990 || cr.T1[0].TG != 53 {
		t.Errorf("tier1 = %+v", cr.T1)
	}
	// tier 2: repeat 0 measures tg 10, repeat 1 measures tg 20 -> the mean
	// is 15 (the last repeat alone, 20, was what used to be kept)
	if len(cr.T2) != 1 || cr.T2[0].Depth != 2048 || cr.T2[0].TG != 15 || cr.T2[0].Repeats != 2 {
		t.Errorf("tier2 = %+v", cr.T2)
	}
	if cr.T1Key == "" || cr.T2Key == "" {
		t.Errorf("fingerprints were not recorded: %+v", cr)
	}
	// warmup + two repeats, in order
	if got := f.count("completion"); got != 3 {
		t.Errorf("completions = %d, want warmup + 2 repeats", got)
	}
	m, _ := loadRun(f.dir)
	if m.Build != "42 (abc1234)" || m.GPUInfo != "fake gpu" {
		t.Errorf("manifest build/gpu = %q / %q", m.Build, m.GPUInfo)
	}
	for _, name := range []string{"run.json", "results.tsv", "results.md", "tier1-base.log", "tier1-base.log.cmd", "server-base.log"} {
		if _, err := os.Stat(filepath.Join(f.dir, name)); err != nil {
			t.Errorf("missing %s", name)
		}
	}
}

func TestRunResumeSkipsMeasuredAndAddsOnlyMissingDepths(t *testing.T) {
	f := newRunFixture(t)
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 1 || f.count("serve") != 1 {
		t.Fatalf("first run: %d bench, %d serve", f.count("bench"), f.count("serve"))
	}

	out, err := f.run()
	if err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 1 || f.count("serve") != 1 {
		t.Errorf("an unchanged re-run must not start anything: %d bench, %d serve", f.count("bench"), f.count("serve"))
	}
	if !strings.Contains(out, "already measured, skipping (resume)") {
		t.Errorf("output does not mention the resume:\n%s", out)
	}

	// patching the sweep: add a depth, measure only that one
	f.t2 = "2048, 4096"
	f.writeConfig()
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 1 {
		t.Errorf("tier 1 is complete and must not re-run, bench ran %d times", f.count("bench"))
	}
	if f.count("serve") != 2 {
		t.Errorf("tier 2 has a new depth: serve ran %d times", f.count("serve"))
	}
	cr := f.load()
	if len(cr.T2) != 2 || cr.T2[0].Depth != 2048 || cr.T2[1].Depth != 4096 || cr.T2[0].TG != 15 {
		t.Errorf("tier2 = %+v", cr.T2)
	}
}

func TestRunFlagChangeInvalidatesStaleRows(t *testing.T) {
	f := newRunFixture(t)
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	if tg := f.load().T1[0].TG; tg != 53 {
		t.Fatalf("setup: tg = %v", tg)
	}

	f.threads = 8
	f.writeConfig()
	out, err := f.run()
	if err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 2 || f.count("serve") != 2 {
		t.Errorf("both phases must be re-measured: %d bench, %d serve", f.count("bench"), f.count("serve"))
	}
	if !strings.Contains(out, "flags or workload changed") {
		t.Errorf("no note about the invalidation:\n%s", out)
	}
	// and the stored number is the new flags' number, not the old one kept
	if tg := f.load().T1[0].TG; tg != 57 {
		t.Errorf("tier1 tg = %v, want 57 (threads 8)", tg)
	}
}

func TestRunForceRemeasuresEverything(t *testing.T) {
	f := newRunFixture(t)
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	if _, err := f.run("-force"); err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 2 || f.count("serve") != 2 {
		t.Errorf("-force: %d bench, %d serve", f.count("bench"), f.count("serve"))
	}
}

func TestRunLoadFailureIsRememberedUntilTheFlagsChange(t *testing.T) {
	f := newRunFixture(t)
	t.Setenv("FAKE_SERVE_FAIL", "--threads 4")

	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	cr := f.load()
	if cr.T2Skip != "server failed to load" || len(cr.T2) != 0 || len(cr.T1) != 1 {
		t.Fatalf("after a load failure: %+v", cr)
	}
	if len(cr.Errors) != 1 || !strings.HasPrefix(cr.Errors[0], "tier2:") || !strings.Contains(cr.Errors[0], "cannot load model") {
		t.Errorf("errors = %v", cr.Errors)
	}

	// resume does not burn a server start reaching the same wall
	out, err := f.run()
	if err != nil {
		t.Fatal(err)
	}
	if f.count("serve") != 1 || !strings.Contains(out, "prior load failure") {
		t.Errorf("a recorded load failure was retried: %d serve starts\n%s", f.count("serve"), out)
	}

	// different flags are a different candidate: retry, and a success clears the marker
	f.threads = 5
	f.writeConfig()
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	cr = f.load()
	if f.count("serve") != 2 || cr.T2Skip != "" || len(cr.T2) != 1 || len(cr.Errors) != 0 {
		t.Errorf("after changing the flags: %d serve starts, %+v", f.count("serve"), cr)
	}
}

func TestRunRefusesADamagedRunJSON(t *testing.T) {
	f := newRunFixture(t)
	if err := os.MkdirAll(f.dir, 0755); err != nil {
		t.Fatal(err)
	}
	damaged := []byte(`{"model": "x", "candidates": [{"name": "ba`)
	writeFile(t, filepath.Join(f.dir, "run.json"), damaged)

	_, err := f.run()
	if err == nil || !strings.Contains(err.Error(), "not valid run JSON") || !strings.Contains(err.Error(), "-force") {
		t.Fatalf("err = %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(f.dir, "run.json")); string(got) != string(damaged) {
		t.Error("a damaged run.json must be left alone, not overwritten")
	}
	if f.count("bench") != 0 || f.count("serve") != 0 {
		t.Error("nothing should have been measured")
	}

	// -force is the explicit way out
	if _, err := f.run("-force"); err != nil {
		t.Fatalf("-force: %v", err)
	}
	if _, err := loadRun(f.dir); err != nil {
		t.Errorf("run.json after -force: %v", err)
	}
}

func TestRunRefusesADirectoryHoldingAnotherModel(t *testing.T) {
	f := newRunFixture(t)
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	other := newTestModel(t)
	f.model = other
	f.writeConfig()
	if _, err := f.run(); err == nil || !strings.Contains(err.Error(), "already holds results for model") {
		t.Errorf("err = %v", err)
	}
}

func TestRunOnlySkipAndPhases(t *testing.T) {
	f := newRunFixture(t)
	if _, err := f.run("-phases", "t1"); err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 1 || f.count("serve") != 0 {
		t.Errorf("-phases t1: %d bench, %d serve", f.count("bench"), f.count("serve"))
	}
	if cr := f.load(); len(cr.T1) != 1 || len(cr.T2) != 0 {
		t.Errorf("%+v", cr)
	}
	if _, err := f.run("-phases", "t2"); err != nil {
		t.Fatal(err)
	}
	if f.count("bench") != 1 || f.count("serve") != 1 {
		t.Errorf("-phases t2 afterwards: %d bench, %d serve", f.count("bench"), f.count("serve"))
	}
	if _, err := f.run("-phases", "t9"); err == nil {
		t.Error("an unknown phase must be rejected")
	}

	g := newRunFixture(t)
	out, err := g.run("-skip", "base")
	if err != nil || g.count("bench") != 0 || !strings.Contains(out, "excluded by -skip") {
		t.Errorf("-skip: %v %d\n%s", err, g.count("bench"), out)
	}
	if _, err := g.run("-only", "nothing-by-that-name"); err != nil || g.count("bench") != 0 {
		t.Errorf("-only: %v %d", err, g.count("bench"))
	}
}

func TestRunRejectsABrokenConfig(t *testing.T) {
	f := newRunFixture(t)
	writeFile(t, f.cfgPath, []byte(fmt.Sprintf("model = %s\n[a]\nthreads = 1\n[b]\ninherit = typo\n", f.model)))
	if _, err := f.run(); err == nil || !strings.Contains(err.Error(), "typo") {
		t.Errorf("err = %v", err)
	}
	if f.count("bench") != 0 {
		t.Error("nothing may run with a broken config")
	}
}

func TestRunInterruptStopsCleanlyAndKeepsResults(t *testing.T) {
	f := newRunFixture(t)
	t.Setenv("FAKE_HANG", "1")

	type result struct {
		err error
		out string
	}
	done := make(chan result, 1)
	go func() {
		out, err := f.run()
		done <- result{err, out}
	}()

	// wait until the fake server is sitting on a measured request
	deadline := time.Now().Add(30 * time.Second)
	for f.count("hang") == 0 {
		if time.Now().After(deadline) {
			t.Fatal("the run never reached a measured request")
		}
		time.Sleep(20 * time.Millisecond)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGINT); err != nil {
		t.Fatal(err)
	}

	var res result
	select {
	case res = <-done:
	case <-time.After(30 * time.Second):
		t.Fatal("the run did not stop after SIGINT")
	}
	if res.err == nil || !strings.Contains(res.err.Error(), "interrupted") {
		t.Fatalf("err = %v", res.err)
	}

	// what was measured before the interrupt is kept ...
	cr := f.load()
	if len(cr.T1) != 1 {
		t.Errorf("tier1 results were lost: %+v", cr)
	}
	// ... and the interrupt is not blamed on the candidate: no error, and
	// above all no sticky "server failed to load" that resume would honor
	if cr.T2Skip != "" || len(cr.Errors) != 0 {
		t.Errorf("an interrupt was recorded as a failure: skip=%q errors=%v", cr.T2Skip, cr.Errors)
	}

	// the server is gone, not orphaned
	var pid int
	for _, l := range fakeLogLines(t, f.log, "pid ") {
		pid, _ = strconv.Atoi(strings.TrimPrefix(l, "pid "))
	}
	if pid == 0 {
		t.Fatal("the fake server never logged its pid")
	}
	gone := false
	for i := 0; i < 100 && !gone; i++ {
		gone = syscall.Kill(pid, 0) == syscall.ESRCH
		if !gone {
			time.Sleep(50 * time.Millisecond)
		}
	}
	if !gone {
		t.Errorf("server process %d survived the interrupt", pid)
	}

	// and the next run picks up where this one stopped
	t.Setenv("FAKE_HANG", "")
	if _, err := f.run(); err != nil {
		t.Fatalf("resume after interrupt: %v", err)
	}
	if cr := f.load(); len(cr.T2) != 1 || cr.T2[0].TG != 15 {
		t.Errorf("after resuming: %+v", cr.T2)
	}
	if f.count("bench") != 1 {
		t.Errorf("tier 1 was complete before the interrupt; bench ran %d times", f.count("bench"))
	}
}

func TestRunWithPinnedCPUsDoesNotLeakThePin(t *testing.T) {
	f := newRunFixture(t)
	orig, err := getAffinity()
	if err != nil || len(orig.list()) < 2 {
		t.Skip("need affinity support and two cpus")
	}
	cpu := orig.list()[0]
	writeFile(t, f.cfgPath, []byte(fmt.Sprintf(`
model = %s
[tier1]
depths = 1000
pp = 64
gen = 8
repeats = 1
[tier2]
depths = 2048
gen = 8
repeats = 1
[pinned]
threads = 1
pin-cpus = %d
[free]
threads = 2
`, f.model, cpu)))
	if out, err := f.run(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	m, _ := loadRun(f.dir)
	for _, name := range []string{"pinned", "free"} {
		cr := m.result(name)
		if cr == nil || len(cr.T1) != 1 || len(cr.T2) != 1 || len(cr.Errors) != 0 {
			t.Errorf("%s: %+v", name, cr)
		}
	}
}

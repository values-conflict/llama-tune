package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// hwFixture makes this machine an HX 370 with a Radeon 890M, as the box in
// the README reports it, and gives back the sysfs dir to edit.
func hwFixture(t *testing.T) (dev string) {
	t.Helper()
	gpuFixture(t, 2500, "55000")
	dev = filepath.Join(gpuSysRoot, "card1", "device")
	for name, v := range map[string]string{
		"vendor": "0x1002\n", "device": "0x150e\n", "revision": "0xc1\n",
		"subsystem_vendor": "0x1002\n", "subsystem_device": "0x0124\n",
		"mem_info_vram_total": "536870912\n", "mem_info_gtt_total": "31138512896\n",
		"power_dpm_force_performance_level": "auto\n",
		"pp_dpm_sclk":                       "0: 600Mhz *\n1: 1100Mhz \n2: 2900Mhz \n",
	} {
		writeFile(t, filepath.Join(dev, name), []byte(v))
	}
	if err := os.Symlink("../../../../bus/pci/drivers/amdgpu", filepath.Join(dev, "driver")); err != nil {
		t.Fatal(err)
	}
	cpu := filepath.Join(t.TempDir(), "cpuinfo")
	writeFile(t, cpu, []byte("processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen AI 9 HX 370 w/ Radeon 890M\n\nprocessor\t: 1\nmodel name\t: AMD Ryzen AI 9 HX 370 w/ Radeon 890M\n"))
	rel := filepath.Join(t.TempDir(), "osrelease")
	writeFile(t, rel, []byte("6.12.107+deb13-amd64\n"))
	oc, or := procCpuinfo, procOSRelease
	procCpuinfo, procOSRelease = cpu, rel
	t.Cleanup(func() { procCpuinfo, procOSRelease = oc, or })
	return dev
}

// hwPower sets the package power on the fixture hwFixture made, without
// rebuilding it (setGPUPower would replace the sysfs tree).
func hwPower(t *testing.T, w float64) func(float64) {
	t.Helper()
	p := filepath.Join(gpuSysRoot, "card1", "device", "hwmon", "hwmon3", "power1_average")
	set := func(w float64) { writeFile(t, p, []byte(strconv.Itoa(int(w*1e6))+"\n")) }
	set(w)
	return set
}

// withState turns persistence on in a temp dir.
func withState(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	old := stateDir
	stateDir = func() string { return dir }
	t.Cleanup(func() { stateDir = old })
	return dir
}

func TestCaptureHardwareReadsTheMachine(t *testing.T) {
	if captureHardware() != nil {
		t.Error("with nothing to read, the machine is unidentified")
	}
	hwFixture(t)
	h := captureHardware()
	if h == nil || h.CPU != "AMD Ryzen AI 9 HX 370 w/ Radeon 890M" || h.Kernel != "6.12.107+deb13-amd64" {
		t.Fatalf("hardware = %+v", h)
	}
	g := h.GPU
	if g == nil || g.Driver != "amdgpu" || g.PCIID != "1002:150e" || g.Revision != "0xc1" || g.Subsystem != "1002:0124" ||
		g.VRAMMiB != 512 || g.GTTMiB != 29696 || g.ClockMinMHz != 600 || g.ClockMaxMHz != 2900 || g.PerfLevel != "auto" {
		t.Errorf("gpu = %+v", g)
	}
	if h.LogicalCPUs == 0 {
		t.Error("no cpu count: the resource probe was dropped")
	}
	// round-trips through run.json
	b, _ := json.Marshal(&RunManifest{Hardware: h})
	var back RunManifest
	if err := json.Unmarshal(b, &back); err != nil || back.Hardware.GPU.PCIID != "1002:150e" {
		t.Errorf("manifest round trip: %v %+v", err, back.Hardware)
	}
}

func TestCPUModel(t *testing.T) {
	for in, want := range map[string]string{
		"processor : 0\nmodel name : Intel(R) Xeon(R)\n": "Intel(R) Xeon(R)",
		"processor : 0\nModel : Raspberry Pi 5\n":        "Raspberry Pi 5",
		"Hardware : BCM2835\n":                           "BCM2835",
		"processor : 0\nmodel name : \n":                 "",
		"":                                               "",
	} {
		if got := cpuModel(in); got != want {
			t.Errorf("cpuModel(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestHardwareKeyNamesTheMachineNotItsMemoryOrKernel(t *testing.T) {
	dev := hwFixture(t)
	a := captureHardware()
	k := a.Key()
	if len(k) != 12 || (*Hardware)(nil).Key() != "" {
		t.Errorf("key %q", k)
	}
	b := *a
	b.Kernel, b.MemMiB, b.LogicalCPUs = "7.0", 65536, 8
	if b.Key() != k {
		t.Error("a kernel or memory change forgot the machine's power budget")
	}
	writeFile(t, filepath.Join(dev, "subsystem_device"), []byte("0x0125\n")) // the same chip on another board
	if captureHardware().Key() == k {
		t.Error("another board's budget would be used for this one")
	}
	writeFile(t, filepath.Join(dev, "subsystem_device"), []byte("0x0124\n"))
	writeFile(t, filepath.Join(dev, "device"), []byte("0x150f\n"))
	if captureHardware().Key() == k {
		t.Error("another GPU shares the key")
	}
}

func TestHardwareLinesAndSummary(t *testing.T) {
	hwFixture(t)
	h := captureHardware()
	h.Power = &PowerBudget{PeakW: 52, SustainedW: 29, BoostSeconds: 199, From: "measured"}
	got := strings.Join(h.Lines(), "\n")
	for _, want := range []string{
		"hardware: AMD Ryzen AI 9 HX 370 w/ Radeon 890M, ", "kernel 6.12.107+deb13-amd64",
		"gpu device: amdgpu 1002:150e (rev c1), 0.5 GiB VRAM + 29.0 GiB GTT, shader clock 600-2900 MHz, perf level auto",
		"power budget: boost to 52 W for about 3m19s, then 29 W sustained (measured)",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in\n%s", want, got)
		}
	}
	if s := h.Summary(); s != "AMD Ryzen AI 9 HX 370 w/ Radeon 890M, gpu 1002:150e" || (*Hardware)(nil).Summary() != "unknown" {
		t.Errorf("summary %q", s)
	}
	if (*Hardware)(nil).Lines() != nil {
		t.Error("an unrecorded run printed hardware lines")
	}
	// no boost seen: just the level
	h.Power = &PowerBudget{SustainedW: 28}
	if got := strings.Join(h.Lines(), "\n"); !strings.Contains(got, "power budget: 28 W sustained") {
		t.Errorf("flat budget: %s", got)
	}
}

func TestSameMachineAndPowerDiffers(t *testing.T) {
	a := &Hardware{CPU: "x"}
	b := &Hardware{CPU: "y"}
	if sameMachine(a, b) || !sameMachine(a, a) || !sameMachine(nil, b) || !sameMachine(a, nil) {
		t.Error("sameMachine")
	}
	p := func(w float64) *Hardware { return &Hardware{Power: &PowerBudget{SustainedW: w}} }
	if powerDiffers(p(28), p(29)) || !powerDiffers(p(28), p(40)) || powerDiffers(p(28), &Hardware{}) || powerDiffers(nil, p(28)) {
		t.Error("powerDiffers")
	}
}

func TestPeakAndBoostFromTheRealTrace(t *testing.T) {
	// the HX 370 trace from warm_test.go: 12 s idle, 220 s at 45 W, a ramp, 28 W
	ws := trace(rep(6, 6), rep(45, 110), []float64{36, 32, 30, 29}, rep(28, 40))
	peak, boost := peakAndBoost(ws, 2*time.Second)
	if tenthW(28.925866666666668) != 28.9 || tenthW(51.059) != 51.1 {
		t.Error("watts are not rounded to a tenth")
	}
	if peak != 45 || boost != 222*time.Second {
		t.Errorf("peak %.0f boost %v", peak, boost)
	}
	if _, boost := peakAndBoost(rep(28, 100), 2*time.Second); boost != 0 {
		t.Errorf("a flat trace has a boost of %v", boost)
	}
	if peak, boost := peakAndBoost(nil, time.Second); peak != 0 || boost != 0 {
		t.Error("empty trace")
	}
}

func TestStateKeepsEveryMachineAndSurvivesDamage(t *testing.T) {
	dir := withState(t)
	hwFixture(t)
	a := captureHardware()
	b := &Hardware{CPU: "another box", GPU: &GPUHardware{PCIID: "10de:2204"}}
	a.Power = &PowerBudget{SustainedW: 99} // the entry's own budget is ms.Power, never a copy inside the hardware
	if err := updateMachine(a, func(ms *machineState) {
		ms.Power = &PowerBudget{PeakW: 52, SustainedW: 29, BoostSeconds: 200, From: "measured"}
	}); err != nil {
		t.Fatal(err)
	}
	if err := updateMachine(b, func(ms *machineState) {}); err != nil {
		t.Fatal(err)
	}
	got := readMachine(a.Key())
	if got == nil || got.Power == nil || got.Power.SustainedW != 29 || got.Hardware.CPU != a.CPU || got.Hardware.Power != nil || got.Updated == "" {
		t.Errorf("machine a = %+v", got)
	}
	if m := readMachine(b.Key()); m == nil || m.Power != nil {
		t.Errorf("machine b = %+v", m)
	}
	if readMachine("nope") != nil || readMachine("") != nil {
		t.Error("an unknown machine has state")
	}

	// a damaged file is not mistaken for a missing one, and a cache is rebuilt
	writeFile(t, filepath.Join(dir, "state.json"), []byte("{not json"))
	if _, err := loadState(); err == nil {
		t.Error("damage went unnoticed")
	}
	if readMachine(a.Key()) != nil {
		t.Error("read state out of a damaged file")
	}
	out := captureStdout(t, func() {
		if err := updateMachine(a, func(ms *machineState) {}); err != nil {
			t.Error(err)
		}
	})
	if !strings.Contains(out, "replacing the unreadable state file") {
		t.Errorf("silently replaced a damaged file: %q", out)
	}
	if readMachine(a.Key()) == nil {
		t.Error("the rebuilt file lost the machine")
	}
	// another version is not guessed at
	writeFile(t, filepath.Join(dir, "state.json"), []byte(`{"version": 99, "machines": {}}`))
	if _, err := loadState(); err == nil || !strings.Contains(err.Error(), "version 99") {
		t.Errorf("version: %v", err)
	}
}

func TestStateOffOrUnwritableIsNotAnError(t *testing.T) {
	hwFixture(t)
	a := captureHardware()
	// persistence off (the test default)
	if err := updateMachine(a, func(*machineState) {}); err != nil || readMachine(a.Key()) != nil {
		t.Errorf("off: %v", err)
	}
	// a path that cannot be a directory: the caller gets an error to report, not a crash
	file := filepath.Join(t.TempDir(), "afile")
	writeFile(t, file, []byte("x"))
	old := stateDir
	stateDir = func() string { return filepath.Join(file, "sub") }
	t.Cleanup(func() { stateDir = old })
	if err := updateMachine(a, func(*machineState) {}); err == nil {
		t.Error("an unwritable state dir reported success")
	}
	if err := updateMachine(nil, func(*machineState) {}); err != nil {
		t.Errorf("nil hardware: %v", err)
	}
}

func TestDefaultStateDir(t *testing.T) {
	t.Setenv("LLAMA_TUNE_STATE", "/some/where")
	if got := defaultStateDir(); got != "/some/where" {
		t.Errorf("env: %q", got)
	}
	t.Setenv("LLAMA_TUNE_STATE", "")
	t.Setenv("XDG_CACHE_HOME", "/xdg")
	if got := defaultStateDir(); got != "/xdg/llama-tune" {
		t.Errorf("cache dir: %q", got)
	}
}

func warmOnce(t *testing.T, w *gpuWarm) string {
	return captureStdout(t, func() {
		w.run(context.Background(), "c", func(stop context.Context) error { <-stop.Done(); return nil })
	})
}

func TestWarmRunRecordsTheBudgetItSawFall(t *testing.T) {
	fastWarm(t)
	set := setGPUPower(t, 45)
	time.AfterFunc(300*time.Millisecond, func() { set(28) })
	w := &gpuWarm{Max: 5 * time.Second}
	warmOnce(t, w)
	o := w.Observed
	if o == nil || o.PeakW < 44 || o.SustainedW < 27 || o.SustainedW > 29 || o.From != "measured" || o.Seen == "" {
		t.Fatalf("observed = %+v", o)
	}
	if got := w.budget(nil); got == nil || got.SustainedW != o.SustainedW {
		t.Errorf("budget = %+v", got)
	}
}

func TestWarmRunAtTheStoredLevelStopsAtOnceAndLearnsNothingNew(t *testing.T) {
	fastWarm(t)
	setGPUPower(t, 28)
	w := &gpuWarm{Max: 5 * time.Second}
	stored := &PowerBudget{PeakW: 52, SustainedW: 29, BoostSeconds: 200, Seen: "2026-12-11T00:00:00Z", From: "measured"}
	w.useState(stored)
	start := time.Now()
	warmOnce(t, w)
	if took := time.Since(start); took > time.Second {
		t.Errorf("took %v: it should stop at the stored level once the window is steady", took)
	}
	if w.Observed != nil || w.Stale {
		t.Errorf("a flat trace taught it something: observed %+v stale %v", w.Observed, w.Stale)
	}
	got := w.budget(nil)
	if got == nil || got.From != "state file" || got.PeakW != 52 || got.BoostSeconds != 200 {
		t.Errorf("budget = %+v: the run should say where the numbers came from", got)
	}
}

func TestWarmRunWhoseStoredLevelIsWrongDiscardsIt(t *testing.T) {
	fastWarm(t)
	setGPUPower(t, 45) // the machine now holds 45 W: the 29 W on file is out of date
	w := &gpuWarm{Max: 400 * time.Millisecond}
	w.useState(&PowerBudget{SustainedW: 29})
	out := warmOnce(t, w)
	if !w.Stale || !strings.Contains(out, "sustained level on file (29 W) was not reached") {
		t.Errorf("stale=%v out=%q", w.Stale, out)
	}
	if got := w.budget(&PowerBudget{SustainedW: 1}); got == nil || got.SustainedW != 1 {
		t.Errorf("a stale level was still reported: %+v", got)
	}
}

func TestUseStateNeedsAWarmUp(t *testing.T) {
	var nilw *gpuWarm
	nilw.useState(&PowerBudget{SustainedW: 28}) // no-ops, no panic
	w := &gpuWarm{Max: 0}
	w.useState(&PowerBudget{SustainedW: 28})
	if w.learned != 0 || w.fromState != nil {
		t.Error("state seeded a warm-up that is off")
	}
	w = &gpuWarm{Max: time.Minute}
	w.useState(nil)
	w.useState(&PowerBudget{})
	if w.learned != 0 {
		t.Error("an empty budget seeded the warm-up")
	}
	if nilw.budget(&PowerBudget{SustainedW: 3}).SustainedW != 3 {
		t.Error("nil warm budget")
	}
}

func TestRunRecordsHardwareAndKeepsWhatItLearned(t *testing.T) {
	fastWarm(t)
	hwFixture(t)
	dir := withState(t)
	set := hwPower(t, 45)
	time.AfterFunc(120*time.Millisecond, func() { set(28) })
	f := newRunFixture(t)
	out, err := f.run("-gpu-warm", "5s")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	m, err := loadRun(f.dir)
	if err != nil {
		t.Fatal(err)
	}
	if m.Hardware == nil || m.Hardware.Power == nil || m.Hardware.Power.SustainedW < 27 || m.Hardware.Power.From != "measured" {
		t.Fatalf("manifest hardware = %+v", m.Hardware)
	}
	if !strings.Contains(out, "- power budget: boost to 45 W") {
		t.Errorf("the report does not say what the machine did:\n%s", out)
	}
	// ... and the machine's file has it for the next sweep
	var sf stateFile
	b, err := os.ReadFile(filepath.Join(dir, "state.json"))
	if err != nil || json.Unmarshal(b, &sf) != nil {
		t.Fatalf("state: %v", err)
	}
	var found *machineState
	for _, ms := range sf.Machines {
		found = ms
	}
	if len(sf.Machines) != 1 || found.Power == nil || found.Power.PeakW < 44 || found.Hardware == nil || found.Hardware.Power != nil {
		t.Errorf("state = %s", b)
	}
}

func TestRunStopsAtTheStoredLevelAndRecordsItCameFromTheFile(t *testing.T) {
	fastWarm(t)
	hwFixture(t)
	withState(t)
	hwPower(t, 28) // already at the sustained level: nothing to see fall
	hw := captureHardware()
	if err := updateMachine(hw, func(ms *machineState) {
		ms.Power = &PowerBudget{PeakW: 52, SustainedW: 28, BoostSeconds: 199, Seen: "2026-12-11T10:00:00Z", From: "measured"}
	}); err != nil {
		t.Fatal(err)
	}
	f := newRunFixture(t)
	// a cap far longer than the test: only the stored level can end the warm-up in time
	start := time.Now()
	out, err := f.run("-gpu-warm", "30s")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if took := time.Since(start); took > 10*time.Second {
		t.Errorf("took %v: the stored level did not end the warm-up", took)
	}
	if !strings.Contains(out, "this machine settled at 28 W on 2026-12-11 (state file)") {
		t.Errorf("no note that the state was used:\n%s", out)
	}
	m, _ := loadRun(f.dir)
	if m.Hardware == nil || m.Hardware.Power == nil || m.Hardware.Power.From != "state file" || m.Hardware.Power.BoostSeconds != 199 {
		t.Errorf("manifest hardware = %+v", m.Hardware)
	}
	// the file is not rewritten with something worse
	if ms := readMachine(hw.Key()); ms.Power == nil || ms.Power.PeakW != 52 || ms.Power.From != "measured" {
		t.Errorf("state power = %+v", ms.Power)
	}
}

func TestRunDiscardsAStoredLevelThatNeverShowedUp(t *testing.T) {
	fastWarm(t)
	hwFixture(t)
	withState(t)
	hwPower(t, 45)
	hw := captureHardware()
	updateMachine(hw, func(ms *machineState) { ms.Power = &PowerBudget{PeakW: 52, SustainedW: 29, From: "measured"} })
	f := newRunFixture(t)
	out, err := f.run("-gpu-warm", "400ms")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "was not reached; discarding it") {
		t.Errorf("no note:\n%s", out)
	}
	if ms := readMachine(hw.Key()); ms == nil || ms.Power != nil {
		t.Errorf("a level the machine no longer holds is still on file: %+v", ms)
	}
	if m, _ := loadRun(f.dir); m.Hardware != nil && m.Hardware.Power != nil && m.Hardware.Power.From == "state file" {
		t.Errorf("the run reports the discarded level: %+v", m.Hardware.Power)
	}
}

func TestRunWithoutAWarmUpStillRecordsTheMachineButNotABudget(t *testing.T) {
	hwFixture(t)
	withState(t)
	f := newRunFixture(t)
	if out, err := f.run("-gpu-warm", "off"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	m, _ := loadRun(f.dir)
	if m.Hardware == nil || m.Hardware.CPU == "" || m.Hardware.Power != nil {
		t.Errorf("hardware = %+v", m.Hardware)
	}
	if ms := readMachine(m.Hardware.Key()); ms == nil || ms.Hardware == nil || ms.Power != nil {
		t.Errorf("state = %+v", ms)
	}
}

func TestResumingOnOtherHardwareWarns(t *testing.T) {
	hwFixture(t)
	f := newRunFixture(t)
	if out, err := f.run("-gpu-warm", "off"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	m, _ := loadRun(f.dir)
	m.Hardware.CPU = "Some Other CPU"
	if err := writeRun(f.dir, m); err != nil {
		t.Fatal(err)
	}
	f.t2 = "2048, 4096"
	f.writeConfig()
	out, err := f.run("-gpu-warm", "off")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "was measured on different hardware (Some Other CPU, gpu 1002:150e) than this machine (AMD Ryzen AI 9 HX 370 w/ Radeon 890M, gpu 1002:150e)") {
		t.Errorf("no warning:\n%s", out)
	}
	// the same machine resumes quietly
	out, _ = f.run("-gpu-warm", "off")
	if strings.Contains(out, "different hardware") {
		t.Errorf("a resume on the same machine warned:\n%s", out)
	}
}

func TestCompareWarnsAboutDifferentHardwareOrPower(t *testing.T) {
	mk := func(cpu string, w float64) string {
		dir := filepath.Join(t.TempDir(), "r")
		m := &RunManifest{Model: "m", Hardware: &Hardware{CPU: cpu, Power: &PowerBudget{SustainedW: w}}}
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := writeRun(dir, m); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	run := func(a, b string) string {
		return captureStdout(t, func() {
			if err := cmdCompare([]string{a, b}); err != nil {
				t.Fatal(err)
			}
		})
	}
	if out := run(mk("A", 28), mk("B", 28)); !strings.Contains(out, "different hardware (A: A; B: B)") {
		t.Errorf("hardware:\n%s", out)
	}
	if out := run(mk("A", 28), mk("A", 15)); !strings.Contains(out, "different sustained power (A: 28 W, B: 15 W)") {
		t.Errorf("power:\n%s", out)
	}
	if out := run(mk("A", 28), mk("A", 29)); strings.Contains(out, "warning") {
		t.Errorf("same machine, same budget:\n%s", out)
	}
}

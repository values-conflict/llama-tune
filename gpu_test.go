package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// the real file from the HX 370 box, 2879 MHz selected
const realSclk = "0: 600Mhz \n1: 2879Mhz *\n2: 2900Mhz \n"

func TestParseActiveClock(t *testing.T) {
	for in, want := range map[string]int{
		realSclk:                    2879,
		"0: 600Mhz *\n1: 1200Mhz\n": 600,
		"0: 600MHz\n1: 1200MHz\n":   0, // nothing selected
		"":                          0,
		"garbage *":                 0,
	} {
		if got := parseActiveClock(in); got != want {
			t.Errorf("parseActiveClock(%q) = %d, want %d", in, got, want)
		}
	}
}

// gpuFixture points gpuSysRoot at a fake amdgpu tree and returns a setter.
func gpuFixture(t *testing.T, mhz int, tempMilli string) func(mhz int, tempMilli string) {
	t.Helper()
	root := t.TempDir()
	old := gpuSysRoot
	gpuSysRoot = root
	t.Cleanup(func() { gpuSysRoot = old })
	dev := filepath.Join(root, "card1", "device")
	if err := os.MkdirAll(filepath.Join(dev, "hwmon", "hwmon3"), 0755); err != nil {
		t.Fatal(err)
	}
	set := func(mhz int, tempMilli string) {
		clk := "0: 600Mhz \n1: " + strconv.Itoa(mhz) + "Mhz *\n"
		if err := os.WriteFile(filepath.Join(dev, "pp_dpm_sclk"), []byte(clk), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dev, "hwmon", "hwmon3", "temp1_input"), []byte(tempMilli+"\n"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	set(mhz, tempMilli)
	return set
}

func TestReadGPU(t *testing.T) {
	if got := readGPU(); got != (gpuSample{}) {
		t.Errorf("no sysfs: %+v", got) // the hermetic default
	}
	gpuFixture(t, 2879, "61000")
	if got := readGPU(); got != (gpuSample{MHz: 2879, TempC: 61}) {
		t.Errorf("fixture: %+v", got)
	}
	// a clock without a temperature sensor still counts
	gpuFixture(t, 1500, "not a number")
	if got := readGPU(); got.MHz != 1500 || got.TempC != 0 {
		t.Errorf("bad temp: %+v", got)
	}
}

func TestGPUSamplerReturnsTheReadingAtStop(t *testing.T) {
	set := gpuFixture(t, 2600, "48000")
	s := startGPUSampler()
	time.Sleep(3 * gpuPoll)
	set(1900, "58000") // the GPU settles after a long prefill
	got := s.stop()    // taken as the request finishes, not the first one
	if got != (gpuSample{MHz: 1900, TempC: 58}) {
		t.Errorf("stop() = %+v, want the last reading", got)
	}
	// no GPU at all: a zero sample, no panic, no hang
	gpuSysRoot = "/nonexistent"
	if got := startGPUSampler().stop(); got != (gpuSample{}) {
		t.Errorf("no GPU: %+v", got)
	}
}

func TestAggregateRepeatsAveragesTheClock(t *testing.T) {
	d := aggregateRepeats([]DepthResult{
		{Depth: 1, PP: 10, TG: 2, PromptN: 5, GPUMHz: 2400, GPUTempC: 60},
		{Depth: 1, PP: 10, TG: 2, PromptN: 5, GPUMHz: 1900, GPUTempC: 0}, // no temperature sensor this time
		{Depth: 1, PP: 0, TG: 0, GPUMHz: 100},                            // failed repeat: ignored entirely
	})
	if d.GPUMHz != 2150 || d.GPUTempC != 60 {
		t.Errorf("mhz %d temp %d", d.GPUMHz, d.GPUTempC)
	}
	if d := aggregateRepeats([]DepthResult{{Depth: 1, PP: 1, TG: 1}}); d.GPUMHz != 0 || d.GPUTempC != 0 {
		t.Errorf("unrecorded stays unrecorded: %+v", d)
	}
}

func TestRunRecordsTheClockInTier2Rows(t *testing.T) {
	gpuFixture(t, 2479, "60000")
	f := newRunFixture(t)
	if out, err := f.run(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	cr := f.load()
	if len(cr.T2) != 1 || cr.T2[0].GPUMHz != 2479 || cr.T2[0].GPUTempC != 60 {
		t.Fatalf("tier2 = %+v", cr.T2)
	}
	if !strings.Contains(mustRead(t, filepath.Join(f.dir, "results.tsv")), "\t2479\t60\n") {
		t.Error("results.tsv lacks the clock columns")
	}
	if len(cr.T1) == 1 && cr.T1[0].GPUMHz != 0 {
		t.Error("tier 1 (llama-bench) is not sampled")
	}
}

func TestRunWithoutAGPUWritesNoClockFields(t *testing.T) {
	f := newRunFixture(t) // gpuSysRoot is /nonexistent
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.Unmarshal([]byte(mustRead(t, filepath.Join(f.dir, "run.json"))), &raw); err != nil {
		t.Fatal(err)
	}
	if s := mustRead(t, filepath.Join(f.dir, "run.json")); strings.Contains(s, "gpu_mhz") || strings.Contains(s, "gpu_temp_c") {
		t.Error("absent hardware must not leave zero-valued fields in run.json")
	}
}

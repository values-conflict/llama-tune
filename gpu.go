package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Why rows carry the GPU's clock and temperature: on Inkling-2 (HX 370) the
// decode rate follows the shader clock (r = 0.95 over 26 requests, ~2% of tg
// per 100 MHz), and the clock depends on what ran just before: a request
// that starts on a cool GPU decoded at 2641 MHz / 11.9 t/s, the same request
// right after two minutes of prefill at 1895 MHz / 10.2 t/s. Within one
// condition the spread was 0.2-0.3%, so the swing between conditions is
// systematic, not noise, and a candidate's position in the sweep biases it.
// Recording the clock makes that visible in the results instead of
// leaving it to be mistaken for a candidate difference. (Qwen's dense decode
// is memory-bound and barely notices; the field is for telling which case a
// run is in.)

// gpuSysRoot is where the amdgpu driver exposes its state. A variable so
// tests can point it at a fixture directory.
var gpuSysRoot = "/sys/class/drm"

// gpuPoll is how often a request's sampler reads the GPU while it waits.
var gpuPoll = 2 * time.Second

// gpuSample is one reading; zero means unavailable (another vendor, no sysfs
// access in a container, ...). Everything here is best effort and silent.
type gpuSample struct {
	MHz    int     // shader clock
	TempC  int     // edge temperature
	PowerW float64 // package power draw, what the warm-up watches
}

var activeClockRe = regexp.MustCompile(`(\d+)\s*[Mm][Hh][Zz]\s*\*`)

// parseActiveClock reads the line the driver marks with * in pp_dpm_sclk
// ("1: 2879Mhz *") and returns its MHz, or 0.
func parseActiveClock(text string) int {
	m := activeClockRe.FindStringSubmatch(text)
	if m == nil {
		return 0
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// readGPU reads the first GPU that exposes a shader clock.
func readGPU() gpuSample {
	clocks, _ := filepath.Glob(filepath.Join(gpuSysRoot, "card*", "device", "pp_dpm_sclk"))
	for _, c := range clocks {
		b, err := os.ReadFile(c)
		if err != nil {
			continue
		}
		s := gpuSample{MHz: parseActiveClock(string(b))}
		if s.MHz == 0 {
			continue
		}
		temps, _ := filepath.Glob(filepath.Join(filepath.Dir(c), "hwmon", "hwmon*", "temp1_input"))
		for _, t := range temps {
			if b, err := os.ReadFile(t); err == nil {
				if milli, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
					s.TempC = milli / 1000
					break
				}
			}
		}
		// microwatts; on an APU amdgpu reports the whole package
		powers, _ := filepath.Glob(filepath.Join(filepath.Dir(c), "hwmon", "hwmon*", "power1_average"))
		for _, p := range powers {
			if b, err := os.ReadFile(p); err == nil {
				if uw, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil && uw > 0 {
					s.PowerW = uw / 1e6
					break
				}
			}
		}
		return s
	}
	return gpuSample{}
}

// gpuSampler watches the GPU while one request is in flight.
type gpuSampler struct {
	stopCh chan struct{}
	wg     sync.WaitGroup
	mu     sync.Mutex
	last   gpuSample
}

func startGPUSampler() *gpuSampler {
	g := &gpuSampler{stopCh: make(chan struct{})}
	g.record()
	g.wg.Add(1)
	go func() {
		defer g.wg.Done()
		t := time.NewTicker(gpuPoll)
		defer t.Stop()
		for {
			select {
			case <-g.stopCh:
				return
			case <-t.C:
				g.record()
			}
		}
	}()
	return g
}

func (g *gpuSampler) record() {
	if s := readGPU(); s.MHz != 0 {
		g.mu.Lock()
		g.last = s
		g.mu.Unlock()
	}
}

// stop returns the reading taken as the request finished: the last stretch
// of a request is its decode, which is what tg measures.
func (g *gpuSampler) stop() gpuSample {
	close(g.stopCh)
	g.wg.Wait()
	g.record()
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.last
}

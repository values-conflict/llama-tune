package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// A run is only comparable with another when they ran on the same machine in
// the same power state, and the numbers alone do not say which: the same
// flags scored 15.29 and 12.91 t/s at 4k on one HX 370 depending on whether
// the firmware's boost allowance was left (see warm.go).  So a run records
// what it ran on (this file), and the power budget the warm-up measured on
// it, in run.json and the report, and the machine's budget is kept between
// runs (state.go) so the next sweep does not have to rediscover it.

// Where the kernel's views live; package vars so tests can point them at
// fixtures (the GPU's sysfs root is gpuSysRoot in gpu.go).
var (
	procCpuinfo   = "/proc/cpuinfo"
	procOSRelease = "/proc/sys/kernel/osrelease"
)

// Hardware is what a run was measured on.
type Hardware struct {
	CPU          string       `json:"cpu,omitempty"`
	LogicalCPUs  int          `json:"logical_cpus,omitempty"`
	PhysicalCPUs int          `json:"physical_cpus,omitempty"`
	MemMiB       int64        `json:"mem_mib,omitempty"`
	MemLimitMiB  int64        `json:"mem_limit_mib,omitempty"` // a cgroup limit below MemMiB
	Kernel       string       `json:"kernel,omitempty"`
	GPU          *GPUHardware `json:"gpu,omitempty"`
	Power        *PowerBudget `json:"power_budget,omitempty"`
}

// GPUHardware is the GPU the driver exposes under /sys/class/drm.
type GPUHardware struct {
	Driver      string `json:"driver,omitempty"`
	PCIID       string `json:"pci_id,omitempty"`    // vendor:device
	Revision    string `json:"revision,omitempty"`  // as the kernel prints it, e.g. 0xc1
	Subsystem   string `json:"subsystem,omitempty"` // vendor:device of the board or machine
	VRAMMiB     int64  `json:"vram_mib,omitempty"`
	GTTMiB      int64  `json:"gtt_mib,omitempty"`
	ClockMinMHz int    `json:"sclk_min_mhz,omitempty"`
	ClockMaxMHz int    `json:"sclk_max_mhz,omitempty"`
	PerfLevel   string `json:"perf_level,omitempty"` // power_dpm_force_performance_level
}

// PowerBudget is what the GPU warm-up learned about the package's power: the
// boost it starts with and the level it is held to afterwards.
type PowerBudget struct {
	PeakW        float64 `json:"peak_w,omitempty"`
	SustainedW   float64 `json:"sustained_w"`
	BoostSeconds int     `json:"boost_s,omitempty"` // about how long the peak lasted
	Seen         string  `json:"seen,omitempty"`    // when it was measured
	From         string  `json:"from,omitempty"`    // "measured" in this run, or "state file"
}

func readTrim(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// cpuModel is the first model name /proc/cpuinfo gives: "model name" on x86,
// "Model" or "Hardware" on the boards that have no such line.
func cpuModel(cpuinfo string) string {
	for _, key := range []string{"model name", "Model", "Hardware"} {
		for _, line := range strings.Split(cpuinfo, "\n") {
			k, v, ok := strings.Cut(line, ":")
			if ok && strings.TrimSpace(k) == key && strings.TrimSpace(v) != "" {
				return strings.TrimSpace(v)
			}
		}
	}
	return ""
}

// readHexID reads a sysfs id such as 0x1002 and returns it without the 0x.
func readHexID(path string) string {
	return strings.TrimPrefix(strings.ToLower(readTrim(path)), "0x")
}

func readMiB(path string) int64 {
	n, err := strconv.ParseInt(readTrim(path), 10, 64)
	if err != nil || n <= 0 {
		return 0
	}
	return n >> 20
}

// readGPUHardware describes the first card with a PCI vendor id.
func readGPUHardware() *GPUHardware {
	devs, _ := filepath.Glob(filepath.Join(gpuSysRoot, "card[0-9]*", "device"))
	for _, dev := range devs {
		vendor := readHexID(filepath.Join(dev, "vendor"))
		if vendor == "" {
			continue
		}
		g := &GPUHardware{
			PCIID:     vendor + ":" + readHexID(filepath.Join(dev, "device")),
			Revision:  readTrim(filepath.Join(dev, "revision")),
			Subsystem: readHexID(filepath.Join(dev, "subsystem_vendor")) + ":" + readHexID(filepath.Join(dev, "subsystem_device")),
			VRAMMiB:   readMiB(filepath.Join(dev, "mem_info_vram_total")),
			GTTMiB:    readMiB(filepath.Join(dev, "mem_info_gtt_total")),
			PerfLevel: readTrim(filepath.Join(dev, "power_dpm_force_performance_level")),
		}
		if g.Subsystem == ":" {
			g.Subsystem = ""
		}
		if target, err := os.Readlink(filepath.Join(dev, "driver")); err == nil {
			g.Driver = filepath.Base(target)
		}
		// the table lists every clock the driver can pick: "0: 600Mhz *"
		for _, line := range strings.Split(readTrim(filepath.Join(dev, "pp_dpm_sclk")), "\n") {
			_, rest, ok := strings.Cut(line, ":")
			f := strings.Fields(rest)
			if !ok || len(f) == 0 {
				continue
			}
			if mhz, err := strconv.Atoi(strings.TrimSuffix(strings.ToLower(f[0]), "mhz")); err == nil {
				if g.ClockMinMHz == 0 || mhz < g.ClockMinMHz {
					g.ClockMinMHz = mhz
				}
				if mhz > g.ClockMaxMHz {
					g.ClockMaxMHz = mhz
				}
			}
		}
		return g
	}
	return nil
}

// captureHardware describes this machine; nil when nothing identifies it.
func captureHardware() *Hardware {
	h := &Hardware{
		CPU:    cpuModel(readTrim(procCpuinfo)),
		Kernel: readTrim(procOSRelease),
		GPU:    readGPUHardware(),
	}
	if h.CPU == "" && h.GPU == nil {
		return nil
	}
	if res, err := probeResources(); err == nil && res != nil {
		h.LogicalCPUs, h.PhysicalCPUs = res.LogicalCPUs, res.PhysicalCPUs
		h.MemMiB = res.MemTotalMiB
		if res.MemLimitMiB > 0 && res.MemLimitMiB < res.MemTotalMiB {
			h.MemLimitMiB = res.MemLimitMiB
		}
	}
	return h
}

// Key identifies the machine a power budget belongs to: the CPU and the GPU
// (ids, revision and subsystem, which tells a laptop's from a mini PC's).
// Memory and kernel are left out on purpose: upgrading either does not change
// what the firmware allows, and a changed key would forget a good budget.
func (h *Hardware) Key() string {
	if h == nil {
		return ""
	}
	parts := []string{h.CPU}
	if g := h.GPU; g != nil {
		parts = append(parts, g.PCIID, g.Revision, g.Subsystem)
	}
	sum := sha256.Sum256([]byte(strings.Join(parts, "|")))
	return hex.EncodeToString(sum[:])[:12]
}

func gib(mib int64) string { return fmt.Sprintf("%.1f GiB", float64(mib)/1024) }

// Lines describes the hardware for the report, one fact per line.
func (h *Hardware) Lines() []string {
	if h == nil {
		return nil
	}
	var out []string
	sys := h.CPU
	if sys == "" {
		sys = "unknown CPU"
	}
	if h.LogicalCPUs > 0 {
		sys += fmt.Sprintf(", %d logical CPUs", h.LogicalCPUs)
	}
	if h.MemMiB > 0 {
		sys += ", " + gib(h.MemMiB)
		if h.MemLimitMiB > 0 {
			sys += " (cgroup limit " + gib(h.MemLimitMiB) + ")"
		}
	}
	if h.Kernel != "" {
		sys += ", kernel " + h.Kernel
	}
	out = append(out, "hardware: "+sys)
	if g := h.GPU; g != nil {
		s := g.PCIID
		if g.Driver != "" {
			s = g.Driver + " " + s
		}
		if g.Revision != "" {
			s += " (rev " + strings.TrimPrefix(g.Revision, "0x") + ")"
		}
		if g.VRAMMiB > 0 {
			s += ", " + gib(g.VRAMMiB) + " VRAM"
		}
		if g.GTTMiB > 0 {
			s += " + " + gib(g.GTTMiB) + " GTT"
		}
		if g.ClockMaxMHz > 0 {
			s += fmt.Sprintf(", shader clock %d-%d MHz", g.ClockMinMHz, g.ClockMaxMHz)
		}
		if g.PerfLevel != "" {
			s += ", perf level " + g.PerfLevel
		}
		out = append(out, "gpu device: "+s)
	}
	if p := h.Power; p != nil && p.SustainedW > 0 {
		s := fmt.Sprintf("%.0f W sustained", p.SustainedW)
		if p.PeakW > p.SustainedW {
			s = fmt.Sprintf("boost to %.0f W", p.PeakW)
			if p.BoostSeconds > 0 {
				s += fmt.Sprintf(" for about %s", (time.Duration(p.BoostSeconds) * time.Second).String())
			}
			s += fmt.Sprintf(", then %.0f W sustained", p.SustainedW)
		}
		if p.From != "" {
			s += " (" + p.From + ")"
		}
		out = append(out, "power budget: "+s)
	}
	return out
}

// Summary is the machine in a few words, for a warning that names two of them.
func (h *Hardware) Summary() string {
	if h == nil {
		return "unknown"
	}
	s := h.CPU
	if s == "" {
		s = "unknown CPU"
	}
	if h.GPU != nil {
		s += ", gpu " + h.GPU.PCIID
	}
	return s
}

// sameMachine is false only when both sides say what they ran on and it
// differs; a run recorded before this existed says nothing.
func sameMachine(a, b *Hardware) bool {
	return a == nil || b == nil || a.Key() == b.Key()
}

// powerDiffers reports whether two runs saw clearly different sustained power.
func powerDiffers(a, b *Hardware) bool {
	if a == nil || b == nil || a.Power == nil || b.Power == nil || a.Power.SustainedW <= 0 || b.Power.SustainedW <= 0 {
		return false
	}
	d := a.Power.SustainedW - b.Power.SustainedW
	if d < 0 {
		d = -d
	}
	return d > 0.12*a.Power.SustainedW
}

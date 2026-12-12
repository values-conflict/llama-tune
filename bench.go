package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

// benchMeta is filled from any llama-bench json row (identical for all rows).
type benchMeta struct {
	BuildCommit string `json:"build_commit"`
	BuildNumber string `json:"build_number"`
	GPUInfo     string `json:"gpu_info"`
	Backends    string `json:"backends"`
}

type benchRow struct {
	NPrompt int     `json:"n_prompt"`
	NGen    int     `json:"n_gen"`
	NDepth  int     `json:"n_depth"`
	AvgTS   float64 `json:"avg_ts"`
	StdTS   float64 `json:"stddev_ts"`
}

// benchBenign are flags that llama-bench does not accept but that cannot
// affect its single-sequence, no-server measurement - reporting them as
// "unmapped" would be noise on every candidate.
var benchBenign = map[string]bool{
	"kv-unified": true, // layout only matters with multiple sequences
	"jinja":      true,
	"parallel":   true,
	"cache-ram":  true,
	"ctx-size":   true, // bench contexts come from -d depths
	"warmup":     true,
}

// benchArgs maps a candidate's resolved flags to llama-bench CLI args, in a
// stable order. Returns the args and the list of flags that could not be
// mapped.
func benchArgs(flags map[string]string, t1 Tier1) ([]string, []string) {
	var args []string
	var unmapped []string
	add := func(short, val string) { args = append(args, short, val) }
	specOff := flags["spec-type"] == "" || flags["spec-type"] == "none"

	ngl := func(v string) string {
		if v == "all" || v == "auto" || v == "-1" {
			return "9999"
		}
		return v
	}

	for _, k := range sortedKeys(flags) {
		v := flags[k]
		switch k {
		case "hf", "model":
			// handled by caller
		case "pin-cpus":
			// consumed by the harness (process affinity)
		case "n-gpu-layers":
			add("-ngl", ngl(v))
		case "threads":
			add("-t", v)
		case "batch-size":
			add("-b", v)
		case "ubatch-size":
			add("-ub", v)
		case "cache-type-k":
			add("-ctk", v)
		case "cache-type-v":
			add("-ctv", v)
		case "split-mode":
			add("-sm", v)
		case "n-cpu-moe":
			add("-ncmoe", v)
		case "cpu-mask":
			add("-C", v)
		case "flash-attn":
			switch strings.ToLower(v) {
			case "true", "on", "yes", "1":
				add("-fa", "on")
			case "false", "off", "no", "0":
				add("-fa", "off")
			default:
				add("-fa", v)
			}
		default:
			if benchBenign[k] {
				continue
			}
			// spec flags are inert when spec-type is none (leftover inheritance)
			if strings.HasPrefix(k, "spec-") && specOff {
				continue
			}
			unmapped = append(unmapped, k)
		}
	}

	// tests
	add("-p", fmt.Sprintf("%d", t1.PP))
	add("-n", fmt.Sprintf("%d", t1.Gen))
	if len(t1.Depths) > 0 {
		var ds []string
		for _, d := range t1.Depths {
			ds = append(ds, fmt.Sprintf("%d", d))
		}
		args = append(args, "-d", strings.Join(ds, ","))
	}
	args = append(args, "-r", fmt.Sprintf("%d", t1.Repeats))
	args = append(args, "-o", "json")
	// progress markers go to stderr (the tier1 log): a log that stops
	// growing is a hung bench, even with no timeout configured
	args = append(args, "--progress")
	return args, unmapped
}

// stallPoll is how often the watchdog looks at the bench log.
var stallPoll = 10 * time.Second

// autoStall is the default stall limit for a bench that goes up to the
// given depths. llama-bench prints a progress marker per phase, and the
// longest legitimate silence is the prefill of the deepest depth, so the
// limit is 30 minutes plus that prefill at a pessimistic 15 t/s (Qwen's
// 65k prefill takes 24 minutes at ~45 t/s; its 234k takes 3 hours at 22).
// A bench that thrashes unified memory goes silent for much longer than
// that - the case this exists for waited out an 8 hour timeout, four times.
func autoStall(depths []int) time.Duration {
	max := 0
	for _, d := range depths {
		if d > max {
			max = d
		}
	}
	return 30*time.Minute + time.Duration(float64(max)/15.0)*time.Second
}

// parseStall reads -t1-stall: "auto" (depth-aware default), "off"/"0"
// (no watchdog), or an explicit duration.
func parseStall(s string, depths []int) (time.Duration, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "auto":
		return autoStall(depths), nil
	case "off", "0", "none":
		return 0, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d < 0 {
		return 0, fmt.Errorf("-t1-stall: want auto, off, or a duration like 90m: %q", s)
	}
	return d, nil
}

// watchStall calls onStall once if the file at path stops growing for
// limit, then returns. It also returns when ctx is done.
func watchStall(ctx context.Context, path string, limit, poll time.Duration, onStall func()) {
	last, changed := int64(-1), time.Now()
	tick := time.NewTicker(poll)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		st, err := os.Stat(path)
		if err != nil {
			continue
		}
		if st.Size() != last {
			last, changed = st.Size(), time.Now()
			continue
		}
		if time.Since(changed) >= limit {
			onStall()
			return
		}
	}
}

// runTier1 executes 'llama bench' for one candidate and returns per-depth
// results. depths overrides cfg.T1.Depths (resume: measure only what is
// missing). timeout bounds the whole bench process (a hung GPU driver
// otherwise blocks the sweep indefinitely); 0 disables the bound. stall,
// when > 0, kills the bench if its log (one progress marker per phase)
// stops growing for that long, which catches a hang or a memory thrash
// hours before the timeout would. A cancelled ctx stops the bench
// (SIGTERM, then SIGKILL after 30s) and is returned as ctx.Err().
func runTier1(ctx context.Context, cfg *Config, cand *Candidate, llamaBin string, runDir string, depths []int, timeout, stall time.Duration, warm *gpuWarm) ([]DepthResult, *benchMeta, error) {
	resolved := cfg.resolved(cand, 0)
	if resolved == nil {
		return nil, nil, fmt.Errorf("candidate %s: broken inherit chain", cand.Name)
	}
	if cand.hasSpec(resolved) {
		return nil, nil, fmt.Errorf("skip: spec-type %s, llama-bench does not support speculative decoding (tier2 only)", resolved["spec-type"])
	}

	t1 := cfg.T1
	if len(depths) > 0 {
		t1.Depths = depths
	}
	flagArgs, unmapped := benchArgs(resolved, t1)
	args := append([]string{"bench"}, flagArgs...)
	if len(unmapped) > 0 {
		fmt.Printf("  tier1: note: flags not mappable to llama-bench (ignored): %s\n", strings.Join(unmapped, ", "))
	}
	if isHFRef(cfg.Model) {
		args = append(args, "-hf", cfg.Model)
	} else {
		args = append(args, "-m", cfg.Model)
	}

	// spend the GPU's boost allowance first, with this candidate's own flags,
	// so the measured tests run in the sustained state (see warm.go).  A
	// separate process is fine: reloading the model right after does not
	// earn the boost back (measured: 28 W from the first second).
	warm.run(ctx, cand.Name, func(stop context.Context) error {
		wt := cfg.T1
		wt.PP, wt.Gen, wt.Repeats, wt.Depths = 1024, 0, 100000, nil
		wf, _ := benchArgs(resolved, wt)
		wargs := append([]string{"bench"}, wf...)
		if isHFRef(cfg.Model) {
			wargs = append(wargs, "-hf", cfg.Model)
		} else {
			wargs = append(wargs, "-m", cfg.Model)
		}
		cmd := exec.CommandContext(stop, llamaBin, wargs...)
		cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
		cmd.WaitDelay = 30 * time.Second // then SIGKILL
		guardOrphan(cmd)
		err := withAffinity(pinCPUs(resolved), cmd.Run)
		if stop.Err() != nil {
			return nil // ended on purpose
		}
		if err == nil {
			err = errors.New("exited on its own")
		}
		return fmt.Errorf("warm-up bench: %w", err)
	})
	if ctx.Err() != nil {
		return nil, nil, ctx.Err()
	}

	logPath := filepath.Join(runDir, fmt.Sprintf("tier1-%s.log", cand.Name))
	logF, err := os.Create(logPath)
	if err != nil {
		return nil, nil, err
	}
	defer logF.Close()

	benchCtx, cancel := ctx, context.CancelFunc(func() {})
	if timeout > 0 {
		benchCtx, cancel = context.WithTimeout(ctx, timeout)
	}
	defer cancel()
	runCtx, stopRun := context.WithCancel(benchCtx)
	defer stopRun()
	var stalled atomic.Bool
	if stall > 0 {
		go watchStall(runCtx, logPath, stall, stallPoll, func() {
			stalled.Store(true)
			stopRun()
		})
	}
	cmd := exec.CommandContext(runCtx, llamaBin, args...)
	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	cmd.WaitDelay = 30 * time.Second // then SIGKILL
	guardOrphan(cmd)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = logF
	if cf, err := os.Create(logPath + ".cmd"); err == nil {
		fmt.Fprintf(cf, "$ %s %s\n", llamaBin, strings.Join(args, " "))
		cf.Close()
	}
	clocks := startBenchClocks(logPath)
	err = withAffinity(pinCPUs(resolved), cmd.Run)
	stopRun() // ends the watcher
	ends := clocks.stop()
	if err != nil {
		if ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		if stalled.Load() {
			return nil, nil, fmt.Errorf("llama bench stalled: no output for %s (hung, or thrashing memory?), killed; see %s", stall, logPath)
		}
		if errors.Is(benchCtx.Err(), context.DeadlineExceeded) {
			return nil, nil, fmt.Errorf("llama bench timed out after %s (hung?), see %s", timeout, logPath)
		}
		return nil, nil, fmt.Errorf("llama bench failed (%v), see %s", err, logPath)
	}

	var rows []map[string]any
	if err := json.Unmarshal(stdout.Bytes(), &rows); err != nil {
		return nil, nil, fmt.Errorf("parsing llama-bench json: %w", err)
	}
	if len(rows) == 0 {
		return nil, nil, fmt.Errorf("llama-bench produced no rows")
	}

	meta := &benchMeta{
		BuildCommit: jsonStr(rows[0]["build_commit"]),
		BuildNumber: jsonStr(rows[0]["build_number"]),
		GPUInfo:     jsonStr(rows[0]["gpu_info"]),
		Backends:    jsonStr(rows[0]["backends"]),
	}
	if meta.BuildNumber == "0" {
		meta.BuildNumber = ""
	}

	// one entry per context depth: pp and tg rows at the same depth merge
	type agg struct {
		pp, tg     float64
		promptN    int
		havePP, TG bool
	}
	results := map[int]*agg{}
	for _, raw := range rows {
		br := benchRow{
			NPrompt: int(num(raw["n_prompt"])),
			NGen:    int(num(raw["n_gen"])),
			NDepth:  int(num(raw["n_depth"])),
			AvgTS:   num(raw["avg_ts"]),
		}
		if br.NGen == 0 && br.NPrompt == 0 {
			continue
		}
		a := results[br.NDepth]
		if a == nil {
			a = &agg{}
			results[br.NDepth] = a
		}
		switch {
		case br.NGen > 0 && br.NPrompt > 0:
			// combined pg test: record both
			a.tg, a.TG = br.AvgTS, true
			a.pp, a.havePP = br.AvgTS, true
			a.promptN = br.NPrompt
		case br.NGen > 0:
			a.tg, a.TG = br.AvgTS, true
		case br.NPrompt > 0:
			a.pp, a.havePP = br.AvgTS, true
			a.promptN = br.NPrompt
		}
	}

	var out []DepthResult
	now := time.Now().UTC().Format(time.RFC3339)
	pos := map[int]int{} // a depth's place in the -d list, which is its place in the run
	listed := t1.Depths
	if len(listed) == 0 {
		listed = []int{0}
	}
	for i, d := range listed {
		if _, dup := pos[d]; !dup {
			pos[d] = i
		}
	}
	for d, a := range results {
		r := DepthResult{Depth: d, PromptN: a.promptN, At: now}
		if i, ok := pos[d]; ok {
			if g, ok := clockAtDepth(ends, t1, i); ok {
				r.GPUMHz, r.GPUTempC = g.MHz, g.TempC
			}
		}
		if a.TG {
			r.TG = a.tg
		}
		if a.havePP {
			r.PP = a.pp
		}
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Depth < out[j].Depth })
	if len(out) == 0 {
		return nil, meta, fmt.Errorf("no usable rows in llama-bench output")
	}
	return out, meta, nil
}

// jsonStr renders a json value (string or number) as a string.
func jsonStr(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case float64:
		return strconv.FormatFloat(t, 'f', -1, 64)
	}
	return ""
}

func num(v any) float64 {
	switch n := v.(type) {
	case float64:
		return n
	case int:
		return float64(n)
	}
	return 0
}

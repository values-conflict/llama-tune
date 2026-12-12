package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

const toolVersion = "0.1.0"

func usage() {
	fmt.Fprintf(os.Stderr, `llama-tune %s - benchmark llama.cpp serving configs

usage:
  llama-tune scan <model> [model...]      scan gguf files (or hf refs) for model intel
  llama-tune plan [flags]                 generate a sweep config from model + hardware
  llama-tune run [flags]                  run the sweep from a config file
  llama-tune report -dir <run>            re-render/summarize a run's results
  llama-tune emit [flags]                 print the run's winner as a models.ini section
  llama-tune compare <runA> <runB>        compare two run directories

run flags:
  -config      config file (required)
  -dir         output directory for results (default: run-<timestamp>)
  -llama-bin   path to the unified llama binary (default: llama)
  -only        comma-separated candidate names to run (default: all)
  -skip        comma-separated candidate names to exclude (inverse of -only)
  -phases      comma-separated list of t1,t2 (default: both)
  -force       re-measure everything, even depths already in -dir
  -t1-timeout  wall-clock bound for each 'llama bench' process (default: 8h,
               0 = no bound); a hung GPU driver otherwise blocks the sweep
               indefinitely. Progress markers are streamed to the tier1 log
               (-progress), so a log that stops growing is a hang.
  -t1-stall    kill a 'llama bench' whose log has not grown for this long
               (default: auto = 30m plus the deepest depth prefilled at
               15 t/s; off = disabled). Catches a hung or memory-thrashing
               bench hours before -t1-timeout would.
  -gpu-warm    before each server start or 'llama bench' is measured, load
               the GPU until its power draw settles out of the firmware's
               boost allowance (2-4 minutes at 45 W, then 28 W on the
               HX 370), so every candidate is measured in the same
               sustained state; the boost earns itself back while the GPU
               idles, so this runs for every candidate, not once (default:
               auto = on where amdgpu reports power, capped at 8m; off;
               or a cap such as 12m)
  -screen      tier-2 screening: measure every candidate only up to this
               depth, then take only the candidates predicted (from a line
               fitted through their shallow rows) to lead at the deepest
               configured depth further. Prefill at the deepest depths is
               almost all of a sweep's time. (default: 0 = off)
  -promote     with -screen: at most this many candidates go deeper (the
               config's first candidate always does too) (default: 3)
  -promote-margin  with -screen: candidates predicted within this fraction
               of the best go deeper (default: 0.10)

emit flags:
  -run         run directory (required)
  -metric      tg (default) or pp
  -depth       depth to rank at (default: the deepest depth every candidate
               measured; candidates without a row at an explicit -depth are
               excluded)
  -phase       t1 or t2 (default: t2 when present); phases are never mixed
  -candidate   print this candidate instead of the winner
  -section     section name (default: the model ref)

re-runs into the same -dir resume: already-measured (candidate, phase,
depth) rows are kept and only the missing ones are measured; a candidate
whose flags changed is re-measured. Results are written after every
candidate, so an interrupted run (Ctrl-C, SIGTERM) keeps what it had.

llama-tune drives the unified 'llama' binary: 'llama bench' for tier 1,
'llama serve' for tier 2, 'llama download' to get models on disk.
`, toolVersion)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	// child processes (fit-params probes, benches, servers) can hard-abort
	// on backend bugs or OOM; their core dumps are multi-GiB duplicates of
	// the logs we already capture, and can fill the box's only disk. The
	// limit is inherited by every process this tool spawns.
	if err := syscall.Setrlimit(syscall.RLIMIT_CORE, &syscall.Rlimit{Cur: 0, Max: 0}); err != nil {
		fmt.Fprintf(os.Stderr, "warning: could not disable core dumps: %v\n", err)
	}
	var err error
	switch os.Args[1] {
	case "scan":
		err = cmdScan(os.Args[2:])
	case "plan":
		err = cmdPlan(os.Args[2:])
	case "run":
		err = cmdRun(os.Args[2:])
	case "report":
		err = cmdReport(os.Args[2:])
	case "emit":
		err = cmdEmit(os.Args[2:])
	case "compare":
		err = cmdCompare(os.Args[2:])
	case "help", "-h", "--help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n", os.Args[1])
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

// resolveModel downloads (if needed) via 'llama download' and returns the
// local gguf path. Local paths are returned as-is.
func resolveModel(llamaBin, ref string) (string, error) {
	if !isHFRef(ref) {
		return ref, nil
	}
	cmd := exec.Command(llamaBin, "download", "-hf", ref)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("%s download %s: %w\n%s", llamaBin, ref, err, string(out))
	}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasSuffix(line, ".gguf") {
			return line, nil
		}
	}
	return "", fmt.Errorf("could not find gguf path in output of %q:\n%s", llamaBin+" download", string(out))
}

func cmdScan(args []string) error {
	fs := flag.NewFlagSet("scan", flag.ExitOnError)
	llamaBin := fs.String("llama-bin", "llama", "path to the llama binary (for downloads)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		return fmt.Errorf("usage: llama-tune scan <model> [model...]")
	}
	for _, ref := range fs.Args() {
		path, err := resolveModel(*llamaBin, ref)
		if err != nil {
			fmt.Printf("%s: %v\n", ref, err)
			continue
		}
		m, err := scanGGUF(path)
		if err != nil {
			fmt.Printf("%s: %v\n", ref, err)
			continue
		}
		printModel(m)
	}
	return nil
}

func printModel(m *ggufModel) {
	fmt.Printf("model:       %s\n", m.Path)
	fmt.Printf("arch:        %s\n", m.Arch)
	fmt.Printf("layers:      %d\n", m.BlockCount)
	fmt.Printf("embd:        %d\n", m.NEmbd)
	if m.NHeads > 0 {
		kv := m.NKVHeads
		if kv <= 0 {
			kv = m.NHeads
		}
		fmt.Printf("attention:   %d heads, %d kv heads (gqa 1:%d)\n", m.NHeads, kv, m.NHeads/kv)
	}
	fmt.Printf("trained ctx: %d\n", m.NContext)
	if m.SlidingWin > 0 {
		fmt.Printf("sliding win: %d\n", m.SlidingWin)
	}
	if m.NExperts > 0 {
		fmt.Printf("moe:         %d experts, %d active\n", m.NExperts, m.NExpertSel)
	}
	if m.FileType != "" {
		fmt.Printf("file type:   %s\n", m.FileType)
	}
	if m.MTP {
		fmt.Printf("MTP:         yes (spec-type draft-mtp supported)\n")
	} else if m.HasNextN {
		fmt.Printf("MTP:         no (nextn tensors present but no complete module)\n")
	} else {
		fmt.Printf("MTP:         no\n")
	}
	// kv cache footprint for common ctx sizes and cache types
	fmt.Printf("kv cache:    ")
	for i, ctx := range []int{32768, 131072, 262144} {
		if i > 0 {
			fmt.Print(", ")
		}
		miB := m.kvMiBFor(ctx, "q4_0", "q4_0")
		if miB < 0 {
			fmt.Printf("%dk: n/a", ctx/1000)
		} else {
			fmt.Printf("%dk: %.0f MiB (q4_0 kv)", ctx/1000, miB)
		}
	}
	fmt.Println()
	if m.SlidingWin > 0 {
		fmt.Printf("             (upper bound: sliding-window layers only keep %d tokens;\n", m.SlidingWin)
		fmt.Printf("             `plan` measures the real size with fit-params)\n")
	}
}

// parsePhases validates -phases ("t1", "t2", "t1,t2").
func parsePhases(s string) (doT1, doT2 bool, err error) {
	for _, p := range strings.Split(s, ",") {
		switch strings.TrimSpace(p) {
		case "t1":
			doT1 = true
		case "t2":
			doT2 = true
		default:
			return false, false, fmt.Errorf("-phases: unknown phase %q (want t1 and/or t2)", p)
		}
	}
	return doT1, doT2, nil
}

func nameSet(csv string) map[string]bool {
	if csv == "" {
		return nil
	}
	set := map[string]bool{}
	for _, n := range strings.Split(csv, ",") {
		set[strings.TrimSpace(n)] = true
	}
	return set
}

// sweep is the state of one `run`: what to measure and where it goes.
type sweep struct {
	ctx       context.Context
	cfg       *Config
	manifest  *RunManifest // starts as the run being resumed (if any); every result lives here
	meta      *benchMeta
	dir       string
	llamaBin  string
	modelPath string
	modelInfo *ggufModel
	doT1      bool
	doT2      bool
	t1Timeout time.Duration
	t1Stall   time.Duration // 0 = no stall watchdog
	warm      *gpuWarm      // nil = no GPU warm-up before measuring

	screen  int     // tier-2 depth up to which every candidate is measured; 0 = no screening
	promote int     // at most this many candidates are taken beyond it
	margin  float64 // ... those predicted within this fraction of the best
}

func cmdRun(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	configPath := fs.String("config", "", "config file (required)")
	dir := fs.String("dir", "", "output directory (default: run-<timestamp>)")
	llamaBin := fs.String("llama-bin", "llama", "path to the unified llama binary")
	only := fs.String("only", "", "comma-separated candidate names (default: all)")
	skip := fs.String("skip", "", "comma-separated candidate names to exclude (inverse of -only)")
	t1Timeout := fs.Duration("t1-timeout", 8*time.Hour, "wall-clock bound for each llama bench process (0 = no bound)")
	t1Stall := fs.String("t1-stall", "auto", "kill a llama bench whose log stops growing for this long: auto, off, or a duration")
	gpuWarmFlag := fs.String("gpu-warm", "auto", "before measuring, load the GPU until its power settles out of the firmware boost (amdgpu): auto, off, or a cap such as 8m")
	screen := fs.Int("screen", 0, "tier-2 screening: measure every candidate only up to this depth, then take just the candidates predicted to lead at the deepest depth further (0 = off)")
	promote := fs.Int("promote", 3, "with -screen: take at most this many candidates beyond the screen depth (the config's first candidate is always taken too)")
	promoteMargin := fs.Float64("promote-margin", 0.10, "with -screen: promote candidates predicted within this fraction of the best at the deepest depth")
	phases := fs.String("phases", "t1,t2", "phases to run: t1 (llama-bench), t2 (live server)")
	force := fs.Bool("force", false, "re-measure everything, even depths already in -dir; also retries candidates skipped after a load failure")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *configPath == "" {
		return fmt.Errorf("-config is required")
	}
	cfg, err := parseConfig(*configPath)
	if err != nil {
		return err
	}
	doT1, doT2, err := parsePhases(*phases)
	if err != nil {
		return err
	}
	stall, err := parseStall(*t1Stall, cfg.T1.Depths)
	if err != nil {
		return err
	}
	warmMax, err := parseWarm(*gpuWarmFlag)
	if err != nil {
		return err
	}
	if *screen < 0 || *promote < 1 || *promoteMargin < 0 || *promoteMargin >= 1 {
		return fmt.Errorf("-screen must be >= 0, -promote >= 1, and -promote-margin in [0, 1)")
	}

	modelPath, err := resolveModel(*llamaBin, cfg.Model)
	if err != nil {
		return err
	}
	modelInfo, err := scanGGUF(modelPath)
	if err != nil {
		fmt.Printf("warning: gguf scan failed: %v\n", err)
		modelInfo = nil
	}

	if *dir == "" {
		*dir = fmt.Sprintf("run-%s", time.Now().Format("20060102-150405"))
	}
	if err := os.MkdirAll(*dir, 0755); err != nil {
		return err
	}
	host, _ := os.Hostname()
	manifest := &RunManifest{
		Tool:       "llama-tune " + toolVersion,
		Time:       time.Now().Format(time.RFC3339),
		Hostname:   host,
		Model:      cfg.Model,
		ModelPath:  modelPath,
		ConfigFile: *configPath,
		ConfigText: cfg.ConfigText,
		LlamaBin:   *llamaBin,
		ModelInfo:  modelInfo,
		Hardware:   captureHardware(),
	}

	// Ctrl-C / SIGTERM stop the current bench or server cleanly, keep what
	// was measured, and end the run; they are not recorded as failures of
	// whatever candidate happened to be in flight.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// resume: a previous run in the same dir keeps its measured rows; only
	// missing (candidate, phase, depth) combinations are measured again
	if !*force {
		p, err := loadRun(*dir)
		switch {
		case err == nil:
			if p.Model != cfg.Model {
				return fmt.Errorf("%s already holds results for model %s; use -force or a fresh -dir", *dir, p.Model)
			}
			manifest.Candidates = p.Candidates
			manifest.Build = p.Build
			manifest.GPUInfo, manifest.Backends = p.GPUInfo, p.Backends
			if manifest.ModelInfo == nil {
				manifest.ModelInfo = p.ModelInfo
			}
			if manifest.Hostname == "" {
				manifest.Hostname = p.Hostname
			}
			if !sameMachine(p.Hardware, manifest.Hardware) {
				fmt.Printf("warning: %s was measured on different hardware (%s) than this machine (%s); its rows and the new ones are kept together, so compare them with care\n",
					*dir, p.Hardware.Summary(), manifest.Hardware.Summary())
			} else if manifest.Hardware != nil && p.Hardware != nil {
				manifest.Hardware.Power = p.Hardware.Power // not re-measured on a resume that never saw a drop
			}
			fmt.Printf("resuming: %d candidate(s) already in %s\n", len(p.Candidates), *dir)
		case errors.Is(err, os.ErrNotExist):
			// a fresh directory
		default:
			// never mistake a damaged run.json for "no run yet": starting
			// over would overwrite the results it still holds
			return fmt.Errorf("%w\n(repair or move it aside, or pass -force to start over)", err)
		}
	}

	sw := &sweep{
		ctx: ctx, cfg: cfg, manifest: manifest, meta: &benchMeta{},
		dir: *dir, llamaBin: *llamaBin, modelPath: modelPath, modelInfo: modelInfo,
		doT1: doT1, doT2: doT2, t1Timeout: *t1Timeout, t1Stall: stall,
		warm:   &gpuWarm{Max: warmMax},
		screen: *screen, promote: *promote, margin: *promoteMargin,
	}
	// what an earlier sweep learned about this machine's power budget, and
	// whatever this one learns goes back, even if it is interrupted
	if ms := readMachine(manifest.Hardware.Key()); ms != nil {
		if sw.warm.useState(ms.Power); sw.warm.fromState != nil {
			p := ms.Power
			fmt.Printf("GPU warm-up: this machine settled at %.0f W on %s (state file); stopping there instead of waiting for a drop\n", p.SustainedW, strings.SplitN(p.Seen, "T", 2)[0])
		}
	}
	defer sw.persistMachine()
	onlySet, skipSet := nameSet(*only), nameSet(*skip)
	if sw.screen > 0 && doT2 {
		var wanted []*Candidate
		for i := range cfg.Candidates {
			c := &cfg.Candidates[i]
			if (onlySet == nil || onlySet[c.Name]) && !(skipSet != nil && skipSet[c.Name]) {
				wanted = append(wanted, c)
			}
		}
		if w := screenWarning(cfg, wanted, sw.screen); w != "" {
			fmt.Println(w)
		}
	}
	var selected []*Candidate
	for i := range cfg.Candidates {
		if ctx.Err() != nil {
			break
		}
		cand := &cfg.Candidates[i]
		if onlySet != nil && !onlySet[cand.Name] {
			continue
		}
		if skipSet != nil && skipSet[cand.Name] {
			fmt.Printf("== candidate %s: excluded by -skip\n", cand.Name)
			continue
		}
		selected = append(selected, cand)
		if err := sw.candidate(cand, sw.screen, true); err != nil {
			return err
		}
	}
	if sw.screen > 0 && doT2 && ctx.Err() == nil {
		if err := sw.deepen(selected); err != nil {
			return err
		}
	}

	if sw.meta.BuildCommit != "" {
		manifest.Build = fmt.Sprintf("%s (%s)", sw.meta.BuildNumber, sw.meta.BuildCommit)
	}
	if sw.meta.GPUInfo != "" {
		manifest.GPUInfo = sw.meta.GPUInfo
		manifest.Backends = sw.meta.Backends
	}
	if err := sw.write(); err != nil {
		return err
	}
	if ctx.Err() != nil {
		return fmt.Errorf("interrupted: %s holds everything measured so far; re-run with the same -dir to resume", *dir)
	}
	fmt.Printf("\nresults written to %s (run.json, results.tsv, results.md)\n\n", *dir)
	if w := clockWarning(manifest); w != "" {
		fmt.Println(w)
		fmt.Println()
	}
	fmt.Println()
	fmt.Println(manifest.markdown())
	return nil
}

// candidate measures what is missing for one candidate and saves the run.
// t2Max, when > 0, leaves tier-2 depths beyond it for later (screening);
// withT1 = false skips tier 1 (the deepening pass: it ran in the first).
// It returns early (after saving) when the run is interrupted.
func (s *sweep) candidate(cand *Candidate, t2Max int, withT1 bool) error {
	cfg := s.cfg
	cr := &CandidateResult{Name: cand.Name}
	// what is already known about this candidate: the resumed run's rows, or
	// the first pass's when this is the deepening pass
	if old := s.manifest.result(cand.Name); old != nil {
		*cr = *old
		cr.Errors = append([]string{}, old.Errors...)
		// migrate load failures recorded before T2Skip existed so they
		// stop being retried: no rows plus a load error is a dead server
		if cr.T2Skip == "" && len(cr.T2) == 0 {
			for _, e := range cr.Errors {
				if strings.Contains(e, "server did not become healthy") ||
					strings.Contains(e, "server failed to load") {
					cr.T2Skip = "server failed to load"
					break
				}
			}
		}
	}
	// an infeasibility note is re-derived below from the current flags
	cr.Errors = withoutPrefix(cr.Errors, "skipped:")
	replaceCandidate(s.manifest, cr)

	fmt.Printf("== candidate %s\n", cand.Name)

	flags := cfg.resolved(cand, 0)
	if flags == nil {
		cr.Errors = append(cr.Errors, "broken inherit chain")
		return s.save(cr)
	}
	resolveAutoSpec(flags, s.modelInfo != nil && s.modelInfo.MTP)

	// fail fast on combinations llama.cpp refuses to load, so the
	// candidate does not burn twenty minutes reaching the same wall
	if reason := infeasible(flags); reason != "" {
		fmt.Printf("  skipped: %s\n", reason)
		cr.Errors = append(cr.Errors, "skipped: "+reason)
		return s.save(cr)
	}

	// rows measured under other flags must not be kept under these
	t1Key := phaseKey("t1", flags, cfg.T1.PP, cfg.T1.Gen, cfg.T1.Repeats)
	t2Key := phaseKey("t2", flags, cfg.T2.Gen, cfg.T2.Repeats, cfg.T2.Warmup, cfg.T2.task(), promptVersion)
	for _, msg := range cr.dropStale(t1Key, t2Key) {
		fmt.Printf("  %s\n", msg)
	}

	if withT1 && s.doT1 && !cand.NoTier1 && cfg.T1.Enabled {
		if cand.hasSpec(flags) {
			cr.T1Skip = "spec decoding not supported by llama-bench"
			cr.T1 = nil
		} else if missing := missingDepths(cfg.T1.Depths, cr.T1); len(missing) == 0 {
			fmt.Printf("  tier1: %d depth(s) already measured, skipping (resume)\n", len(cfg.T1.Depths))
		} else {
			fmt.Printf("  tier1: running llama-bench (%d new depth(s): %s)\n", len(missing), joinInts(missing))
			t1, meta, err := runTier1(s.ctx, cfg, cand, s.llamaBin, s.dir, missing, s.t1Timeout, s.t1Stall, s.warm)
			if meta != nil && s.meta.BuildCommit == "" {
				*s.meta = *meta
			}
			cr.T1 = mergePhase(cr.T1, t1)
			for _, d := range t1 {
				fmt.Printf("  [%s] tier1 depth %6d: pp %7.1f t/s, tg %7.2f t/s\n", cand.Name, d.Depth, d.PP, d.TG)
			}
			if err != nil && s.ctx.Err() == nil {
				cr.Errors = append(cr.Errors, "tier1: "+err.Error())
			}
		}
		if len(cr.T1) > 0 {
			cr.T1Key = t1Key
		}
	}
	if s.ctx.Err() != nil {
		return s.save(cr)
	}

	wl := cfg.T2
	wl.Depths = depthsUpTo(effectiveT2Depths(cfg, cand), t2Max)
	t2Want := wl.Depths
	if s.doT2 && !cand.NoTier2 {
		if cr.T2Skip != "" {
			// a prior run recorded a load failure for this candidate under
			// these flags; re-running reaches the same wall. -force (which
			// does not load the prior run) or changing the flags retries.
			fmt.Printf("  tier2: skipped (prior load failure, use -force to retry)\n")
		} else if missing := missingDepths(t2Want, cr.T2); len(missing) == 0 {
			fmt.Printf("  tier2: %d depth(s) already measured, skipping (resume)\n", len(t2Want))
		} else {
			fmt.Printf("  tier2: running server (%d new depth(s): %s)\n", len(missing), joinInts(missing))
			wl.Depths = missing
			t2, err := runTier2(s.ctx, cand, flags, wl, s.modelPath, s.llamaBin, s.dir, s.warm)
			cr.T2 = mergePhase(cr.T2, t2)
			if err != nil && s.ctx.Err() == nil {
				cr.Errors = append(cr.Errors, "tier2: "+err.Error())
				if errors.Is(err, errLoadFailed) {
					// deterministic for this config+box: remember it so resume
					// does not burn minutes re-reaching the same load failure
					cr.T2Skip = "server failed to load"
				}
			}
		}
		if len(cr.T2) > 0 || cr.T2Skip != "" {
			cr.T2Key = t2Key
		}
		if s.manifest.Build == "" {
			s.manifest.Build = extractBuild(serverLogPath(s.dir, cand.Name))
		}
	}
	if s.ctx.Err() == nil {
		clearSatisfiedErrors(cr, "tier1", cfg.T1.Depths, cr.T1)
		clearSatisfiedErrors(cr, "tier2", t2Want, cr.T2)
	}
	// incremental: an interrupted run keeps everything measured so far
	return s.save(cr)
}

// deepen is the second half of screening: every candidate has been measured
// up to the screen depth, so rank them by predicted tg at the deepest
// configured depth, say who goes further and who stays shallow (and why,
// in the results), and measure the rest of the depths for the promoted only.
func (s *sweep) deepen(cands []*Candidate) error {
	r := promoteSet(s.manifest, s.cfg, cands, s.screen, s.promote, s.margin)
	if len(r.Predicted) == 0 && len(r.Always) == 0 {
		return nil
	}
	promoted := map[string]bool{}
	for _, n := range r.Promoted {
		promoted[n] = true
	}
	fmt.Printf("\n== screening at depth %d: predicted tg at depth %d\n", s.screen, r.Target)
	for _, c := range cands {
		v, ok := r.Predicted[c.Name]
		if !ok {
			if why, always := r.Always[c.Name]; always {
				fmt.Printf("  %-24s %7s        goes deeper (%s)\n", c.Name, "-", why)
			}
			continue
		}
		verdict := "stays shallow"
		if promoted[c.Name] {
			verdict = "goes deeper"
		}
		fmt.Printf("  %-24s %7.2f t/s (%s)  %s\n", c.Name, v, r.How[c.Name], verdict)
		if l := r.LeftOut[c.Name]; len(l) > 0 {
			fmt.Printf("  %-24s   left out of its fit: depth %s, measured at a shader clock far from the other candidates' (see the clock notes)\n", "", joinInts(l))
		}
	}
	// the notes explain the empty deep cells in results.md; saved before the
	// long part so an interruption keeps them
	for _, c := range cands {
		if cr := s.manifest.result(c.Name); cr != nil {
			cr.ScreenNote = r.Notes[c.Name]
		}
	}
	if err := s.write(); err != nil {
		return err
	}
	for _, c := range cands {
		if !promoted[c.Name] {
			continue
		}
		if s.ctx.Err() != nil {
			break
		}
		if err := s.candidate(c, 0, false); err != nil {
			return err
		}
	}
	if s.ctx.Err() == nil {
		if lines := checkScreening(s.manifest, r, s.screen); len(lines) > 0 {
			fmt.Printf("\n== screening check at depth %d: predicted vs measured tg\n", r.Target)
			for _, l := range lines {
				fmt.Printf("  %s\n", l)
			}
		}
	}
	return nil
}

func (s *sweep) save(cr *CandidateResult) error {
	cr.Errors = dedupStrings(cr.Errors)
	replaceCandidate(s.manifest, cr)
	return s.write()
}

// persistMachine records this machine in the state file, with the power
// budget the warm-up measured or an end to the one on file if it proved wrong.
func (s *sweep) persistMachine() {
	hw := s.manifest.Hardware
	if hw == nil {
		return
	}
	err := updateMachine(hw, func(ms *machineState) {
		switch {
		case s.warm != nil && s.warm.Observed != nil:
			p := *s.warm.Observed
			ms.Power = &p
		case s.warm != nil && s.warm.Stale:
			ms.Power = nil
		}
	})
	if err != nil {
		fmt.Printf("note: could not save the machine's state: %v\n", err)
	}
}

// write saves the manifest with the power budget the warm-up has learned so
// far, so an interrupted run still says what it measured on.
func (s *sweep) write() error {
	if h := s.manifest.Hardware; h != nil {
		h.Power = s.warm.budget(h.Power)
	}
	return writeRun(s.dir, s.manifest)
}

// infeasible returns a reason when the flag set is one llama.cpp refuses
// to load, or "" when it may work.
func infeasible(flags map[string]string) string {
	fa := strings.ToLower(flags["flash-attn"])
	if fa != "false" && fa != "off" && fa != "no" && fa != "0" {
		return ""
	}
	quantKV := func(t string) bool {
		t = strings.ToLower(t)
		return t != "" && t != "f16" && t != "bf16"
	}
	if quantKV(flags["cache-type-k"]) || quantKV(flags["cache-type-v"]) {
		return "quantized kv cache requires flash-attn (llama refuses to load this)"
	}
	return ""
}

// resolveAutoSpec expands spec-type = auto using the model's MTP capability.
func resolveAutoSpec(flags map[string]string, mtp bool) {
	if flags["spec-type"] != "auto" {
		return
	}
	if mtp {
		flags["spec-type"] = "draft-mtp"
		if _, ok := flags["spec-draft-n-max"]; !ok {
			flags["spec-draft-n-max"] = "3"
		}
	} else {
		// same values as the built-in --spec-default
		flags["spec-type"] = "ngram-mod"
		flags["spec-ngram-mod-n-min"] = "48"
		flags["spec-ngram-mod-n-max"] = "64"
		flags["spec-ngram-mod-n-match"] = "24"
	}
}

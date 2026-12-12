package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// fitProbe is the result of one `llama fit-params` call for a kv type.
// The printed args give the placement; the trace log gives the memory
// projection at the requested ctx, which anchors the local memory model.
type fitProbe struct {
	KV        string
	Requested int
	Fitted    int // -c from the printed args; equals Requested when it fits
	Fits      bool
	NGl       string
	OT        string
	SizeMiB   int64 // "projected to use N MiB" at the requested ctx
	FreeMiB   int64 // "vs. N MiB of free/total memory"
	LoCtx     int   // second, smaller anchor ctx (0 = not probed)
	LoSizeMiB int64 // "projected to use" at LoCtx; the difference of the two
	// projections is the measured per-token memory growth
	Err error
}

var fitLineRe = regexp.MustCompile(`projected to use (\d+) MiB of (?:device|host) memory vs\. (\d+) MiB of (?:free|total)(?: (?:device|host))? memory`)

// rePlainQ matches the canonical cache quantizations (q4_0, q8_0, ...)
// as opposed to exotics like iq4_nl.
var rePlainQ = regexp.MustCompile(`^q\d+_`)

// kvTypesFromBinary asks the llama build itself which kv cache types it
// supports, so the plan never drifts from the binary that will run it.
func kvTypesFromBinary(llamaBin string) ([]string, error) {
	out, err := exec.Command(llamaBin, "serve", "-h").CombinedOutput()
	if err != nil {
		return nil, err
	}
	lines := strings.Split(string(out), "\n")
	for i, line := range lines {
		if !strings.Contains(line, "--cache-type-k") || strings.Contains(line, "draft") {
			continue
		}
		for j := i; j < len(lines) && j < i+6; j++ {
			if rest, ok := strings.CutPrefix(strings.TrimSpace(lines[j]), "allowed values: "); ok {
				var types []string
				for _, t := range strings.Split(rest, ",") {
					t = strings.TrimSpace(t)
					if t != "" {
						types = append(types, t)
					}
				}
				if len(types) > 0 {
					return types, nil
				}
			}
		}
	}
	return nil, fmt.Errorf("no kv type list in %s serve -h", llamaBin)
}

// runFitParams asks llama.cpp to fit ctx on the local hardware with the
// given kv cache type and returns the placement plus the memory projection.
func runFitParams(llamaBin, modelRef string, modelLocal bool, kv string, ctx, marginMiB int) fitProbe {
	var args []string
	if modelLocal {
		args = append(args, "fit-params", "-m", modelRef)
	} else {
		args = append(args, "fit-params", "-hf", modelRef)
	}
	args = append(args,
		"-c", strconv.Itoa(ctx),
		"-ctk", kv, "-ctv", kv,
		"--fit-target", strconv.Itoa(marginMiB),
		"-lv", "4",
	)
	out, err := exec.Command(llamaBin, args...).CombinedOutput()
	if err != nil {
		return fitProbe{KV: kv, Requested: ctx, Err: fmt.Errorf("fit-params: %w\n%s", err, string(out))}
	}
	fp := fitProbe{KV: kv, Requested: ctx}
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "-c ") {
			fields := strings.Fields(line)
			if len(fields) >= 4 {
				fp.Fitted, _ = strconv.Atoi(fields[1])
				fp.NGl = fields[3]
				for i, f := range fields {
					if f == "-ot" && i+1 < len(fields) {
						fp.OT = strings.Trim(strings.Join(fields[i+1:], " "), "\"")
					}
				}
				fp.Fits = fp.Fitted >= ctx
			}
			continue
		}
		if m := fitLineRe.FindStringSubmatch(line); m != nil {
			fp.SizeMiB, _ = strconv.ParseInt(m[1], 10, 64)
			fp.FreeMiB, _ = strconv.ParseInt(m[2], 10, 64)
		}
	}
	if fp.Fitted == 0 {
		fp.Err = fmt.Errorf("fit-params printed no args:\n%s", string(out))
	}
	return fp
}

// memModel answers "does (kv, ctx, parallel) fit, and how much is left".
// Anchor: fit-params' projection at (kv, trainedCtx, 1 slot) minus the KV
// part gives weights+compute, which is constant for the model.
type memModel struct {
	probes  map[string]fitProbe // per kv type
	res     *Resources
	margin  int64
	osResv  int64
	envMiB  int64              // planning envelope
	kvMiB   map[string]float64 // MiB per token per kv type
	wPlusC  map[string]int64   // weights + compute, per kv type
	bounded map[string]bool    // kv whose memory does not scale with ctx
	anchor  int                // ctx the projections were measured at

	// buf, when set, replaces the fit-params extrapolation above with what
	// real loads reported (weights, kv, and the ubatch x ctx compute
	// buffer), evaluated at ubatch size ub.
	buf *bufferModel
	ub  int
}

func newMemModel(res *Resources, m *ggufModel, probes []fitProbe, marginMiB, osReserveMiB int64, anchorCtx int) *memModel {
	mm := &memModel{
		probes:  map[string]fitProbe{},
		res:     res,
		margin:  marginMiB,
		osResv:  osReserveMiB,
		kvMiB:   map[string]float64{},
		wPlusC:  map[string]int64{},
		bounded: map[string]bool{},
		anchor:  anchorCtx,
	}
	var devFree int64
	for _, p := range probes {
		mm.probes[p.KV] = p
		if p.Err != nil || p.SizeMiB <= 0 {
			continue
		}
		if p.LoSizeMiB > 0 && p.LoCtx > 0 && anchorCtx > p.LoCtx {
			// measured slope: the growth between the two anchors, which is
			// exact for linear-kv arches and ~0 for flat-kv ones; clamp at
			// 0 (a negative means the large ctx spilled to host)
			slope := float64(p.SizeMiB-p.LoSizeMiB) / float64(anchorCtx-p.LoCtx)
			if slope < 0 {
				slope = 0
			}
			mm.kvMiB[p.KV] = slope
			mm.wPlusC[p.KV] = p.LoSizeMiB - int64(slope*float64(p.LoCtx))
		} else {
			kt, _ := m.kvBytesPerToken(p.KV, p.KV)
			mm.kvMiB[p.KV] = kt / (1024 * 1024)
			mm.wPlusC[p.KV] = p.SizeMiB - int64(mm.kvMiB[p.KV]*float64(anchorCtx))
		}
		// flat kv: the whole-anchor growth is a rounding error against the
		// footprint (or the footprint does not cover the linear kv at all):
		// this architecture does not store per-token kv that scales with
		// ctx (bounded attention with constant recurrent state, e.g.
		// inkling2). The linear model is unusable; the measured anchor
		// footprint is the per-slot upper bound instead.
		if mm.wPlusC[p.KV] <= 0 || mm.kvMiB[p.KV]*float64(anchorCtx) < float64(p.SizeMiB)*0.05 {
			mm.bounded[p.KV] = true
			mm.wPlusC[p.KV] = p.SizeMiB
			mm.kvMiB[p.KV] = 0
		}
		if devFree == 0 || p.FreeMiB < devFree {
			devFree = p.FreeMiB
		}
	}
	// envelope: the smaller of what the device reports and what the
	// container may actually use (cgroup limit), minus an OS reserve
	env := res.MemAvailMiB - osReserveMiB
	if devFree > 0 && devFree < env {
		env = devFree
	}
	mm.envMiB = env
	return mm
}

func (mm *memModel) usable(kv string) bool {
	_, ok := mm.wPlusC[kv]
	return ok
}

// usageMiB estimates total memory for (kv, ctx, parallel slots).
// Bounded kv does not scale with ctx; the anchor footprint is re-counted
// per slot (weights are shared between slots, so this overestimates and
// errs safe).
func (mm *memModel) usageMiB(kv string, ctx, parallel int) int64 {
	if mm.buf != nil {
		if v, ok := mm.buf.UsageMiB(kv, ctx*parallel, mm.ub); ok {
			return int64(math.Ceil(v))
		}
	}
	if mm.bounded[kv] {
		return int64(parallel) * mm.wPlusC[kv]
	}
	return mm.wPlusC[kv] + int64(mm.kvMiB[kv]*float64(ctx)*float64(parallel))
}

// fits reports whether (kv, ctx, parallel) fits and the headroom in MiB.
func (mm *memModel) fits(kv string, ctx, parallel int) (bool, int64) {
	head := mm.envMiB - mm.margin - mm.usageMiB(kv, ctx, parallel)
	return head >= 0, head
}

// maxCtx is the largest ctx that fits for (kv, parallel slots). Usage is
// linear in ctx, so this is exact: 0 when even one token would not fit.
// Bounded kv is only measured at the anchor, so it can never be projected
// beyond it: the anchor when the bound fits, else 0.
func (mm *memModel) maxCtx(kv string, parallel int) int {
	if !mm.usable(kv) {
		return 0
	}
	if mm.buf != nil {
		if n := mm.buf.MaxCtx(kv, mm.ub, parallel, float64(mm.envMiB-mm.margin)); n >= 0 {
			return n
		}
	}
	if mm.bounded[kv] {
		if mm.envMiB-mm.margin-int64(parallel)*mm.wPlusC[kv] >= 0 {
			return mm.anchor
		}
		return 0
	}
	if mm.kvMiB[kv] <= 0 {
		return 0
	}
	room := mm.envMiB - mm.margin - mm.wPlusC[kv]
	if room <= 0 {
		return 0
	}
	return int(float64(room) / (mm.kvMiB[kv] * float64(parallel)))
}

// cacheRamMiB is the projected room for the server prompt cache.
func (mm *memModel) cacheRamMiB(kv string, ctx, parallel int) int64 {
	ok, head := mm.fits(kv, ctx, parallel)
	if !ok {
		return 0
	}
	v := head / 256 * 256 // round down to a readable step
	if v > 16384 {
		v = 16384
	}
	return v
}

// tier1Depths is the tier-1 depth ladder for a context: 4k to 16k, or from 1k
// when the context is too small for that.
func tier1Depths(ctx int) []int {
	d := ladder(minInt(ctx, 16384), 4096)
	if len(d) == 0 {
		d = ladder(ctx, 1024)
	}
	if len(d) == 0 {
		d = []int{ctx}
	}
	return d
}

func ladder(max, step int) []int {
	var out []int
	for d := step; d <= max; d *= 2 {
		out = append(out, d)
	}
	return out
}

func joinInts(v []int) string {
	s := make([]string, len(v))
	for i, n := range v {
		s[i] = strconv.Itoa(n)
	}
	return strings.Join(s, ", ")
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// cmdPlan emits a sweep config derived from the model and the local
// hardware. The user reviews and tweaks it before running.
func cmdPlan(args []string) error {
	fs := flag.NewFlagSet("plan", flag.ExitOnError)
	model := fs.String("hf", "", "hf ref or local gguf path (required)")
	llamaBin := fs.String("llama-bin", "llama", "path to the unified llama binary")
	ctx := fs.Int("ctx", 0, "target context size (default: the model's trained ctx)")
	margin := fs.Int64("margin", 1024, "memory margin to keep free, MiB")
	osReserve := fs.Int64("os-reserve", 2560, "memory reserved for the OS/container bookkeeping, MiB")
	minTradeoffCtx := fs.Int("min-ctx", 32768, "smallest ctx to offer in parallel trade-off sections")
	noLoadProbe := fs.Bool("no-load-probe", false, "skip loading the model to measure its real buffers (faster, but trusts fit-params, which misses buffers that grow with ubatch x ctx)")
	probeUBs := fs.String("probe-ubs", "256,512,1024", "ubatch sizes to load-probe, comma-separated; the baseline's and the tier-1 ubatch ladder come from these")
	probeTimeout := fs.Duration("probe-timeout", 10*time.Minute, "how long one load probe may take to come up")
	memOverride := fs.Int64("mem", 0, "plan against this many MiB of memory instead of the detected amount (0 = detect)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *model == "" {
		return fmt.Errorf("-hf is required")
	}
	local := !isHFRef(*model)
	modelPath, err := resolveModel(*llamaBin, *model)
	if err != nil {
		return err
	}
	m, err := scanGGUF(modelPath)
	if err != nil {
		return err
	}
	target := *ctx
	if target <= 0 {
		target = int(m.NContext)
	}
	if target <= 0 {
		return fmt.Errorf("no context size: pass -ctx")
	}
	res, err := probeResources()
	if err != nil {
		return err
	}
	if *memOverride > 0 {
		res.MemAvailMiB = *memOverride
	}
	ubList, err := parseIntList(*probeUBs)
	if err != nil {
		return fmt.Errorf("-probe-ubs: %w", err)
	}

	kvTypes, err := kvTypesFromBinary(*llamaBin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "warning: %v; probing the common set\n", err)
		kvTypes = []string{"q4_0", "q8_0", "f16"}
	}
	var probes []fitProbe
	for _, kv := range kvTypes {
		fmt.Fprintf(os.Stderr, "fit-params: probing kv %s at ctx %d ...\n", kv, target)
		fp := runFitParams(*llamaBin, *model, local, kv, target, int(*margin))
		if fp.Err != nil {
			probes = append(probes, fp)
			fmt.Fprintf(os.Stderr, "  skipped: %v\n", fp.Err)
			continue
		}
		// second, cheap anchor: the difference of the two projections is the
		// per-token memory growth the architecture actually does. Flat-kv
		// arches (bounded attention, recurrent state) grow nothing between
		// the anchors, and the geometry-based linear model would mis-state
		// their headroom and trade-offs.
		if lo := minInt(target/4, 32768); lo >= 4096 && lo < target {
			fmt.Fprintf(os.Stderr, "fit-params: probing kv %s at ctx %d (slope) ...\n", kv, lo)
			if lp := runFitParams(*llamaBin, *model, local, kv, lo, int(*margin)); lp.Err == nil {
				fp.LoCtx, fp.LoSizeMiB = lo, lp.SizeMiB
			}
		}
		probes = append(probes, fp)
		fmt.Fprintf(os.Stderr, "  -> fits=%v (fitted ctx %d, ngl %s, %d MiB used of %d MiB)\n",
			fp.Fits, fp.Fitted, fp.NGl, fp.SizeMiB, fp.FreeMiB)
	}
	if len(probes) == 0 {
		return fmt.Errorf("no kv type could be probed")
	}
	mm := newMemModel(res, m, probes, *margin, *osReserve, target)
	if mm.envMiB <= 0 {
		return fmt.Errorf("could not determine a memory envelope; pass --margin or -os-reserve")
	}

	// kv classification shared by primary selection and variant dedup.
	// Class = floor(bits per element): q4_0 and iq4_nl are both the 4-bit
	// class (they share a block layout, so the same size; only the
	// codebook differs).
	if m.BlockCount <= 0 || m.kvHeads() <= 0 || m.NHeads <= 0 || m.NEmbd <= 0 {
		return fmt.Errorf("model has no usable attention metadata (arch %q: blocks %d, heads %d, kv heads %d, embd %d); cannot size the kv cache",
			m.Arch, m.BlockCount, m.NHeads, m.NKVHeads, m.NEmbd)
	}
	kvElems := float64(m.kvLayers()) * float64(m.kvHeads()) * float64(m.headDimK()+m.headDimV())
	// bits per element of one cache: kt sums K+V and kvElems counts both
	kvClass := func(kv string) int {
		kt, err := m.kvBytesPerToken(kv, kv)
		if err != nil || kvElems <= 0 {
			return -1
		}
		return int(8.0 * kt / kvElems)
	}
	// canonical: plain q* types rank above exotics (iq*, ...) within a class
	kvRank := func(kv string) int {
		if rePlainQ.MatchString(kv) {
			return 0
		}
		return 1
	}

	// primary = the most compact bit-width class that fits the target ctx;
	// within the class the canonical type wins. Otherwise: furthest ctx.
	primaryKV := ""
	primaryFitted := 0
	bestClass, bestRank := 1<<30, 2
	for _, p := range probes {
		if p.Err != nil || !p.Fits || !mm.usable(p.KV) {
			continue
		}
		cls := kvClass(p.KV)
		if cls < 0 {
			continue
		}
		rank := kvRank(p.KV)
		if cls < bestClass || (cls == bestClass && rank < bestRank) {
			bestClass, bestRank = cls, rank
			primaryKV, primaryFitted = p.KV, p.Fitted
		}
	}
	if primaryKV == "" {
		for _, p := range probes {
			if p.Err != nil {
				continue
			}
			if p.Fitted > primaryFitted {
				primaryKV, primaryFitted = p.KV, p.Fitted
			}
		}
	}
	if primaryKV == "" {
		// every probe failed: there is nothing to base a config on, and
		// emitting "cache-type-k = " would only fail later in `run`
		var first error
		for _, p := range probes {
			if p.Err != nil {
				first = p.Err
				break
			}
		}
		return fmt.Errorf("no kv cache type could be fit-probed on this machine: %v", first)
	}
	if primaryFitted == 0 {
		primaryFitted = target
	}
	ctxSize := primaryFitted
	if ctxSize <= 0 {
		ctxSize = target
	}
	if mm.probes[primaryKV].Fitted < target {
		fmt.Fprintf(os.Stderr, "note: %d does not fully fit with %s kv; using ctx %d\n", target, primaryKV, ctxSize)
	}

	// Load probes: fit-params misses buffers that grow with ubatch x ctx
	// (Inkling-2: ~200 bytes per pair, 100x Qwen's), so measure them by
	// really loading the model, and pick the baseline's ubatch and ctx from
	// what actually fits.
	chosenUB := 1024 // the historical default, when nothing was probed
	var buf *bufferModel
	var choice batchChoice
	var probeNotes []string
	if !*noLoadProbe {
		pr := mm.probes[primaryKV]
		tgt := probeTarget{LlamaBin: *llamaBin, Model: *model, Local: local, NGL: "all", Timeout: *probeTimeout}
		if pr.OT != "" {
			tgt.NGL, tgt.OT = pr.NGl, pr.OT
		}
		buf, probeNotes = probeBuffers(tgt, primaryKV, ctxSize, 4096, ubList, func(f string, a ...any) { fmt.Fprintf(os.Stderr, f+"\n", a...) })
		if buf != nil {
			mm.buf = buf
			choice = chooseBatching(buf, primaryKV, float64(mm.envMiB-mm.margin), ctxSize, *minTradeoffCtx, 512)
			chosenUB = choice.UB
			mm.ub = chosenUB
			fmt.Fprintf(os.Stderr, "load probe: %s\n", choice.Reason)
			if choice.Ctx > 0 && choice.Ctx < ctxSize {
				fmt.Fprintf(os.Stderr, "note: ctx %d does not fit with %s kv at any probed ubatch; using ctx %d\n", ctxSize, primaryKV, choice.Ctx)
				ctxSize = choice.Ctx
			}
		} else {
			fmt.Fprintf(os.Stderr, "note: load probes gave no usable buffer model; falling back to the fit-params projections\n")
		}
	}

	baseOK, _ := mm.fits(primaryKV, ctxSize, 1)
	cacheRam := mm.cacheRamMiB(primaryKV, ctxSize, 1)
	if !baseOK {
		fmt.Fprintf(os.Stderr, "note: baseline itself does not fit in the envelope; see the trade-off sections\n")
	}

	var b strings.Builder
	c := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }

	// hybrid models carry kv in only a subset of their layers; make that
	// visible or the kv sizing in the memory model looks unexplained
	layers := fmt.Sprintf("%d layers", m.BlockCount)
	if m.kvLayers() != m.BlockCount {
		layers = fmt.Sprintf("%d layers (%d kv)", m.BlockCount, m.kvLayers())
	}
	c("# generated by llama-tune plan")
	c("# model: %s", *model)
	if m.MTP {
		c("# arch: %s, %s, embd %d, trained ctx %d, gqa %d kv heads, mtp yes (%d nextn layer(s)), moe %v",
			m.Arch, layers, m.NEmbd, m.NContext, m.NKVHeads, m.NextNLayer, m.NExperts > 0)
	} else {
		c("# arch: %s, %s, embd %d, trained ctx %d, gqa %d kv heads, mtp %v, moe %v",
			m.Arch, layers, m.NEmbd, m.NContext, m.NKVHeads, m.MTP, m.NExperts > 0)
	}
	c("# hardware: %s", res.String())
	c("# memory model: envelope %d MiB (margin %d, os reserve %d)", mm.envMiB, *margin, *osReserve)
	if buf != nil {
		c("# load probes (real loads, kv %s, flash-attn on): weights %.0f MiB; per ubatch, in MiB:", buf.KV, buf.Weights)
		for _, ub := range buf.UBs() {
			f := buf.Fits[ub]
			c("#   ubatch %-5d compute %.0f + %.4f*ctx, kv %.0f + %.4f*ctx", ub, f.CA, f.CS, f.KVA, f.KVS)
		}
		var fr []string
		for _, p := range choice.Frontier {
			if p.MaxCtx >= 1<<30 {
				fr = append(fr, fmt.Sprintf("ubatch %d: any", p.UB))
			} else {
				fr = append(fr, fmt.Sprintf("ubatch %d: %d", p.UB, floorTo(p.MaxCtx, 1024)))
			}
		}
		c("# largest ctx that fits (1 slot): %s", strings.Join(fr, ", "))
		c("# baseline: %s", choice.Reason)
	}
	for _, n := range probeNotes {
		c("# load probe: %s", n)
	}
	for _, p := range probes {
		if p.Err != nil {
			c("# fit kv=%s: probe failed", p.KV)
			continue
		}
		c("# fit kv=%s: requested %d -> fitted %d, %d MiB of %d MiB, ngl %s",
			p.KV, p.Requested, p.Fitted, p.SizeMiB, p.FreeMiB, p.NGl)
	}
	var boundedKV []string
	for _, p := range probes {
		if mm.bounded[p.KV] {
			boundedKV = append(boundedKV, p.KV)
		}
	}
	if len(boundedKV) > 0 {
		c("#")
		c("# note: for %s the kv cache does not scale with ctx (this arch bounds", strings.Join(boundedKV, ", "))
		c("# per-layer attention and carries long range in constant state), so")
		c("# the trade-off math below re-uses the measured ctx-%d footprint per", ctxSize)
		c("# slot - an upper bound; parallel slots above 1 are not probed.")
		c("#")
	}
	if !baseOK {
		c("#")
		c("# WARNING: the baseline (%s kv at ctx %d) does not fit this envelope - every", primaryKV, ctxSize)
		c("# speed candidate below is infeasible as written. Lower -os-reserve, raise")
		c("# -margin, or pick a smaller ctx / coarser kv before running.")
		c("#")
	}
	c("#")
	c("# active candidates benchmark speed (one knob at a time from baseline)")
	c("# commented sections are memory/capacity trade-offs: same t/s per token,")
	c("# different context size, parallelism, and prompt cache - pick consciously")
	c("")
	if local {
		c("model = %s", *model)
	} else {
		c("hf = %s", *model)
	}
	c("ctx-size = %d", ctxSize)
	c("jinja = true")
	c("parallel = 1")
	c("kv-unified = true")
	c("cache-type-k = %s", primaryKV)
	c("cache-type-v = %s", primaryKV)
	c("# prompt cache sized from the projected headroom (0 = no room left)")
	c("cache-ram = %d", cacheRam)
	c("")
	// Tier 1 is llama-bench: no server, so it isolates what a server run cannot
	// (prompt processing under different batch sizes, kernel-level switches,
	// the thread count), and it reads the same on every run.  It is not where
	// the tg-vs-depth curve is measured: that is tier 2, on the real server,
	// and a llama-bench ladder to 64k mostly repeats it (tg agreed within 1-2%
	// on Qwen) at the price of prefilling every depth again.  So its depths are
	// shallow, and the candidates that only change the curve skip it.
	t1Depths := tier1Depths(ctxSize)
	t1ctx := t1Depths[len(t1Depths)-1]
	c("# tier 1 (llama-bench) is for prompt processing and kernel-level knobs at shallow depths;")
	c("# the tg-vs-depth curve is tier 2's job, so tier-1 depths are kept shallow")
	c("[tier1]")
	c("pp = 4096")
	c("gen = 64")
	c("repeats = 2")
	c("depths = %s", joinInts(t1Depths))
	c("")
	c("[tier2]")
	c("gen = 256")
	c("repeats = 1")
	c("warmup = true")
	c("depths = %s", joinInts(ladder(ctxSize, 4096)))
	c("")

	c("[baseline]")
	p := mm.probes[primaryKV]
	if p.OT != "" {
		c("n-gpu-layers = %s", p.NGl)
		c("override-tensor = %s", p.OT)
	} else {
		c("n-gpu-layers = all")
	}
	c("threads = %d", res.PhysicalCPUs)
	c("flash-attn = true")
	c("batch-size = 4096")
	c("ubatch-size = %d", chosenUB)
	if m.MTP {
		c("spec-type = draft-mtp")
		c("spec-draft-n-max = 2")
	} else {
		c("spec-type = ngram-mod")
		c("spec-ngram-mod-n-min = 48")
		c("spec-ngram-mod-n-max = 64")
		c("spec-ngram-mod-n-match = 24")
	}
	c("")
	c("[baseline-nospec]")
	c("inherit = baseline")
	c("spec-type = none")
	c("")
	// flash-attn off is only loadable with f16 kv (quantized kv requires FA),
	// and f16 needs more memory. Prefer the primary's ctx (the fair comparison);
	// drop to the largest f16 ctx that fits only if f16 cannot fit the primary's
	// ctx. That ctx must be set explicitly, or the server allocates the (much
	// larger) global ctx for the f16 cache and OOMs the box.
	noFaCtx := minInt(ctxSize, mm.maxCtx("f16", 1))
	if noFaCtx < *minTradeoffCtx {
		c("# no-fa: f16 kv (required with flash-attn off) fits no usable ctx here (max %d), skipping", noFaCtx)
		c("")
	} else {
		c("# note: no-fa forces f16 kv; that fits ctx %d on this machine (global is %d)", noFaCtx, ctxSize)
		if buf != nil {
			c("# (the load probes ran with flash-attn on; with it off the compute buffer is larger -")
			c("# 1.4x-3x on the models measured so far - so this ctx is optimistic)")
		}
		c("[no-fa]")
		c("inherit = baseline-nospec")
		c("flash-attn = false")
		c("cache-type-k = f16")
		c("cache-type-v = f16")
		c("ctx-size = %d", noFaCtx)
		c("spec-type = none")
		c("depths = %s", joinInts(ladder(minInt(noFaCtx, 131072), 4096)))
		c("")
	}

	// kv cache variants: one per bit-width class. Adjacent types (q4_0 /
	// q4_1 / iq4_nl) differ by <10%, so testing every type that fits would
	// burn hours for noise - the canonical type represents the class.
	usedClass := map[int]bool{}
	if cls := kvClass(primaryKV); cls >= 0 {
		usedClass[cls] = true
	}
	for _, kv := range kvTypes {
		p := mm.probes[kv]
		if kv == primaryKV || p.Err != nil || !mm.usable(kv) {
			continue
		}
		cls := kvClass(kv)
		if cls < 0 || usedClass[cls] {
			continue
		}
		// one knob at a time: compare each cache precision at the primary's
		// ctx. If a type does not fit there it cannot be compared fairly -
		// emitting it at a reduced ctx would confound precision with length.
		ok, head := mm.fits(kv, ctxSize, 1)
		if !ok {
			c("# kv %s: needs ~%d MiB at ctx %d but only %d MiB is usable (headroom %d MiB), skipping",
				p.KV, mm.usageMiB(kv, ctxSize, 1), ctxSize, mm.envMiB, head)
			continue
		}
		usedClass[cls] = true
		c("# kv cache variant: %s (fits ctx %d, headroom %d MiB)", p.KV, ctxSize, head)
		c("[kv-%s]", p.KV)
		c("inherit = baseline-nospec")
		c("cache-type-k = %s", p.KV)
		c("cache-type-v = %s", p.KV)
		c("spec-type = none")
		c("tier1 = no") // a cache type changes the curve over depth, which tier 2 measures
		c("depths = %s", joinInts(ladder(minInt(ctxSize, 131072), 4096)))
		c("")
	}

	// thread counts from the container's actual CPU view: the baseline runs
	// one thread per physical core, so the other axis is every logical
	// cpu the container may use (SMT siblings, within any cpu quota)
	if t := res.EffectiveCPUs; t != res.PhysicalCPUs {
		c("[threads-%d]", t)
		c("inherit = baseline-nospec")
		c("threads = %d", t)
		c("spec-type = none")
		c("depths = %s", joinInts(ladder(minInt(ctxSize, 65536), 4096)))
		c("")
	}

	// performance-core pin: only useful when CPU inference carries weight,
	// i.e. the fit probe left layers on the CPU (and only exists on P/E parts).
	// Threads = physical P-cores: one thread per core, SMT off. The plain
	// threads-* candidates above already cover full-width SMT on/off.
	if len(res.FastCPUs) > 0 && p.NGl != "all" && p.OT == "" {
		th := res.FastPhysical
		if th < 1 {
			th = len(res.FastCPUs)
		}
		c("# P-core cluster: %s (%d physical). One thread per P-core, SMT off.", joinInts(res.FastCPUs), th)
		c("[fast-cpus]")
		c("inherit = baseline-nospec")
		c("threads = %d", th)
		c("pin-cpus = %s", joinInts(res.FastCPUs))
		c("spec-type = none")
		c("depths = %s", joinInts(ladder(minInt(ctxSize, 65536), 4096)))
		c("")
	}

	// prompt processing: ubatch ladder, cheap enough to run in tier1 only.
	// With a buffer model the ladder is the probed ubatch sizes (the rest are
	// unmeasured, and Inkling-2's ubatch 2048 was OOM-killed mid-bench), and
	// only those whose tier-1 context fits; without one it is the old pair.
	ladderUBs := []int{512, 2048}
	t1need := t1ctx + 4096 + 64 // the deepest tier-1 depth plus its pp/gen tokens: what llama-bench allocates
	if buf != nil {
		ladderUBs = nil
		for _, ub := range buf.UBs() {
			if ub != chosenUB {
				ladderUBs = append([]int{ub}, ladderUBs...) // ascending
			}
		}
	}
	for _, ub := range ladderUBs {
		if buf != nil {
			if use, ok := buf.UsageMiB(primaryKV, t1need, ub); ok && use > float64(mm.envMiB-mm.margin) {
				c("# ubatch %d: needs ~%.0f MiB at tier-1 depth %d but only %d MiB is usable, skipping", ub, use, t1ctx, mm.envMiB-mm.margin)
				c("")
				continue
			}
		}
		c("# prompt processing only: llama-bench pp tests, no server needed")
		c("[ubatch-%d]", ub)
		c("inherit = baseline-nospec")
		c("ubatch-size = %d", ub)
		c("spec-type = none")
		c("tier2 = no")
		c("")
	}

	if m.MTP {
		// sweep n_max around the baseline (=2). The upper bound is a small fixed
		// number - the optimal n_max is set by the model's verify/draft cost
		// ratio and the draft-acceptance decay, not by hardware speed (a faster
		// box speeds draft and verify proportionally). Cap it at the model's MTP
		// depth when that is the clamp: draft-mtp clamps n_max to nextn_predict_layers
		// when the module is multi-layer, so values above it would just alias.
		specCap := 5
		if m.NextNLayer > 1 {
			specCap = minInt(specCap, int(m.NextNLayer))
		}
		for _, n := range []int{1, 3, 4, 5} {
			if n > specCap {
				continue
			}
			c("[spec%d]", n)
			c("inherit = baseline")
			c("spec-draft-n-max = %d", n)
			c("tier1 = no")
			c("")
		}
		if m.NextNLayer > 1 {
			c("# note: this model has a %d-layer MTP module; n_max above %d is clamped by llama.cpp", m.NextNLayer, specCap)
			c("")
		}
	}
	// without MTP the baseline already is ngram-mod with these values, so this
	// section would measure the same flags twice (on Inkling the two scored
	// 18% apart purely from when in the sweep each ran, see the README); with
	// MTP it is the comparison against the draft model
	if m.MTP {
		c("[spec-ngram]")
		c("inherit = baseline-nospec")
		c("spec-type = ngram-mod")
		c("spec-ngram-mod-n-min = 48")
		c("spec-ngram-mod-n-max = 64")
		c("spec-ngram-mod-n-match = 24")
		c("tier1 = no")
		c("")
	}

	// memory/capacity trade-offs, commented out: each section is a
	// (ctx, parallel) point that fits, with the prompt cache it leaves room for
	if mm.usable(primaryKV) {
		c("# ---- trade-offs (uncomment to benchmark; none of these change t/s per token) ----")
		levels := []int{ctxSize}
		for l := ctxSize / 2; l >= *minTradeoffCtx; l /= 2 {
			levels = append(levels, l)
		}
		any := false
		for _, n := range []int{2, 3, 4} {
			for _, l := range levels {
				ok, _ := mm.fits(primaryKV, l, n)
				if !ok {
					continue
				}
				cr := mm.cacheRamMiB(primaryKV, l, n)
				if !any {
					c("# each section below fits with the stated prompt cache headroom:")
					any = true
					c("")
				}
				c("# [parallel-%d-%s]", n, depthLabel(l))
				c("# inherit = baseline-nospec")
				c("# ctx-size = %d", l)
				c("# parallel = %d", n)
				c("# cache-ram = %d", cr)
				c("# spec-type = none")
				c("# depths = %s", joinInts(ladder(l, 4096)))
				c("#")
			}
		}
		if !any {
			c("# no (ctx, parallel) trade-off fits at or above %d ctx", *minTradeoffCtx)
		}
		c("")
	}

	c("# escape hatch: move heavy tensors around by hand, e.g.")
	c("# [ot-host-io]")
	c("# inherit = baseline-nospec")
	c("# override-tensor = output=CPU,token_embd=CPU")
	c("# spec-type = none")

	fmt.Fprint(os.Stdout, b.String())
	return nil
}

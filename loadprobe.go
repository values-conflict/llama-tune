package main

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

// A load probe starts a real `llama serve`, waits for it to come up (or die),
// and reads back the buffers it allocated from its own log. It costs about
// as long as loading the model (~20 s for a 17 GiB gguf) and is the
// authoritative answer to "does this (kv type, ctx, ubatch) fit": for
// Inkling-2 `fit-params` projected 23.6 GiB where the real context needed
// 17 GiB of weights plus a compute buffer of ~100 GiB, because that buffer
// grows with ubatch x ctx (~200 bytes per pair) while for Qwen it is flat.

// bufferSizes is what one context creation allocated, summed over devices.
type bufferSizes struct {
	ModelMiB   float64 // weights
	KVMiB      float64 // kv cache (and recurrent state)
	ComputeMiB float64 // graph compute buffers, the worst-case reserve
}

var (
	bufferLineRe = regexp.MustCompile(`(\S+)\s+(model|KV|RS|compute) buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?) MiB`)
	allocFailRe  = regexp.MustCompile(`failed to allocate (?:\S+ )?buffer of size (\d+)`)
)

// parseBufferSizes sums the "<device> <kind> buffer size = N MiB" lines of
// a llama log: model, KV (plus RS, recurrent state) and compute buffers.
func parseBufferSizes(log string) bufferSizes {
	var s bufferSizes
	for _, m := range bufferLineRe.FindAllStringSubmatch(log, -1) {
		v, _ := strconv.ParseFloat(m[3], 64)
		switch m[2] {
		case "model":
			s.ModelMiB += v
		case "KV", "RS":
			s.KVMiB += v
		case "compute":
			s.ComputeMiB += v
		}
	}
	return s
}

// parseAllocFailure returns the largest "failed to allocate ... of size N"
// in the log, in MiB (0 when there is none).
func parseAllocFailure(log string) float64 {
	var max float64
	for _, m := range allocFailRe.FindAllStringSubmatch(log, -1) {
		if n, err := strconv.ParseFloat(m[1], 64); err == nil && n/1048576 > max {
			max = n / 1048576
		}
	}
	return max
}

// probeTarget says what to load: the model and where its layers go.
type probeTarget struct {
	LlamaBin string
	Model    string // hf ref or local path
	Local    bool
	NGL      string // n-gpu-layers ("all" when empty)
	OT       string // override-tensor, when the model does not fit on the gpu
	Timeout  time.Duration
}

// loadProbe is one real load at (kv, ctx, ubatch).
type loadProbe struct {
	KV             string
	Ctx, Batch, UB int
	Loaded         bool
	Sizes          bufferSizes // buffers reported (on a failed load: those before the failure)
	FailedMiB      float64     // the allocation that failed, when one did
	Err            error
}

func (t probeTarget) args(kv string, ctx, batch, ub, port int) []string {
	args := []string{"serve"}
	if t.Local {
		args = append(args, "-m", t.Model)
	} else {
		args = append(args, "-hf", t.Model)
	}
	ngl := t.NGL
	if ngl == "" {
		ngl = "all"
	}
	args = append(args,
		"-c", strconv.Itoa(ctx), "-b", strconv.Itoa(batch), "-ub", strconv.Itoa(ub),
		"-ngl", ngl, "-fa", "on", "-ctk", kv, "-ctv", kv, "-np", "1",
		"--host", "127.0.0.1", "--port", strconv.Itoa(port), "--no-warmup", "-lv", "4")
	if t.OT != "" {
		args = append(args, "-ot", t.OT)
	}
	return args
}

// runLoadProbe starts the server, waits for "listening on" (loaded) or for
// the process to exit (failed to load), reads the buffers it reported, and
// stops it again.
func runLoadProbe(t probeTarget, kv string, ctx, batch, ub int) loadProbe {
	p := loadProbe{KV: kv, Ctx: ctx, Batch: batch, UB: ub}
	port, err := freePort()
	if err != nil {
		p.Err = err
		return p
	}
	logF, err := os.CreateTemp("", "llama-tune-probe-*.log")
	if err != nil {
		p.Err = err
		return p
	}
	defer os.Remove(logF.Name())
	defer logF.Close()

	cmd := exec.Command(t.LlamaBin, t.args(kv, ctx, batch, ub, port)...)
	cmd.Stdout, cmd.Stderr = logF, logF
	srv, err := startServer(cmd, nil)
	if err != nil {
		p.Err = err
		return p
	}
	defer srv.stop()

	timeout := t.Timeout
	if timeout <= 0 {
		timeout = 10 * time.Minute
	}
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()

	readLog := func() string { b, _ := os.ReadFile(logF.Name()); return string(b) }
wait:
	for {
		select {
		case <-srv.done:
			p.Err = fmt.Errorf("server exited before it was listening")
			break wait
		case <-deadline.C:
			p.Err = fmt.Errorf("server not listening after %s", timeout)
			break wait
		case <-tick.C:
			if strings.Contains(readLog(), "listening on") {
				p.Loaded = true
				break wait
			}
		}
	}
	log := readLog()
	p.Sizes = parseBufferSizes(log)
	p.FailedMiB = parseAllocFailure(log)
	if p.Loaded && p.Sizes.ModelMiB == 0 {
		// it came up, but its log has no "model buffer size" lines: a llama
		// build with a different log format. A model built from zeros would
		// say everything fits, so refuse it.
		p.Loaded = false
		p.Err = fmt.Errorf("the server log has no buffer sizes (a llama build with another log format?)")
	}
	if !p.Loaded && p.FailedMiB > 0 {
		p.Err = fmt.Errorf("%w: failed to allocate %.0f MiB (compute buffers at ctx %d, ubatch %d)", p.Err, p.FailedMiB, ctx, ub)
	}
	return p
}

// ubFit is the measured memory of one ubatch size as a line in ctx:
// kv = KVA + KVS*ctx and compute = CA + CS*ctx (MiB).
type ubFit struct {
	UB               int
	KVA, KVS, CA, CS float64
}

// fitUB draws the line through two loaded probes at different ctx.
func fitUB(lo, hi loadProbe) ubFit {
	d := float64(hi.Ctx - lo.Ctx)
	line := func(a, b float64, ctxLo int) (intercept, slope float64) {
		slope = math.Max(0, (b-a)/d)
		return math.Max(0, a-slope*float64(ctxLo)), slope
	}
	f := ubFit{UB: lo.UB}
	f.KVA, f.KVS = line(lo.Sizes.KVMiB, hi.Sizes.KVMiB, lo.Ctx)
	f.CA, f.CS = line(lo.Sizes.ComputeMiB, hi.Sizes.ComputeMiB, lo.Ctx)
	return f
}

// bufferModel predicts total memory for any (kv type, ctx, ubatch) from the
// probes: weights are constant, kv and compute are linear in ctx per ubatch.
// The compute buffer does not depend on the kv type, and kv scales with the
// type's bytes per element, so one kv type's probes cover them all.
type bufferModel struct {
	KV      string // the kv type the probes ran with
	Weights float64
	Fits    map[int]ubFit
	Notes   []string // why some ubatch sizes could not be modelled
}

// buildBufferModel turns probes (two per ubatch, at different ctx) into a
// model. A ubatch with only one loaded probe is dropped. Returns nil when no
// ubatch could be modelled.
func buildBufferModel(kv string, probes []loadProbe) *bufferModel {
	byUB := map[int][]loadProbe{}
	for _, p := range probes {
		if p.Loaded {
			byUB[p.UB] = append(byUB[p.UB], p)
		}
	}
	b := &bufferModel{KV: kv, Fits: map[int]ubFit{}}
	for ub, ps := range byUB {
		if len(ps) < 2 {
			continue
		}
		sort.Slice(ps, func(i, j int) bool { return ps[i].Ctx < ps[j].Ctx })
		if ps[0].Ctx == ps[len(ps)-1].Ctx {
			continue
		}
		b.Fits[ub] = fitUB(ps[0], ps[len(ps)-1])
		for _, p := range ps {
			b.Weights = math.Max(b.Weights, p.Sizes.ModelMiB)
		}
	}
	if len(b.Fits) == 0 {
		return nil
	}
	return b
}

// UBs lists the modelled ubatch sizes, largest first.
func (b *bufferModel) UBs() []int {
	var out []int
	for ub := range b.Fits {
		out = append(out, ub)
	}
	sort.Sort(sort.Reverse(sort.IntSlice(out)))
	return out
}

// kvRatio is the kv-bytes-per-element of kv relative to the probed type.
func (b *bufferModel) kvRatio(kv string) (float64, bool) {
	a, err1 := kvBytesPerElem(kv)
	p, err2 := kvBytesPerElem(b.KV)
	if err1 != nil || err2 != nil || p == 0 {
		return 0, false
	}
	return a / p, true
}

// UsageMiB predicts the total for n context tokens at the given ubatch.
func (b *bufferModel) UsageMiB(kv string, n, ub int) (float64, bool) {
	f, ok := b.Fits[ub]
	r, ok2 := b.kvRatio(kv)
	if !ok || !ok2 {
		return 0, false
	}
	return b.Weights + r*(f.KVA+f.KVS*float64(n)) + f.CA + f.CS*float64(n), true
}

// MaxCtx is the largest ctx whose total, with the given number of slots
// (n = ctx x slots, as the kv cache is sized), stays within budgetMiB:
// 0 when nothing fits, math.MaxInt32 when memory does not grow with ctx,
// -1 when the ubatch or kv type is not modelled.
func (b *bufferModel) MaxCtx(kv string, ub, slots int, budgetMiB float64) int {
	f, ok := b.Fits[ub]
	r, ok2 := b.kvRatio(kv)
	if !ok || !ok2 {
		return -1
	}
	fixed := b.Weights + r*f.KVA + f.CA
	perTok := (r*f.KVS + f.CS) * float64(slots)
	if budgetMiB <= fixed {
		return 0
	}
	if perTok <= 0 {
		return math.MaxInt32
	}
	return int((budgetMiB - fixed) / perTok)
}

// frontierPoint is the largest ctx one ubatch size can hold.
type frontierPoint struct{ UB, MaxCtx int }

// batchChoice is the ubatch/ctx pair the baseline should use.
type batchChoice struct {
	UB, Ctx  int
	Fits     bool // false: not even the smallest ubatch holds minCtx
	Reason   string
	Frontier []frontierPoint // per modelled ubatch, largest first (uncapped)
}

func floorTo(n, step int) int { return n / step * step }

// chooseBatching picks the baseline's ubatch and ctx from the buffer model:
//
//  1. the largest ubatch that holds the full target ctx;
//  2. else, the default ubatch (when modelled) if it holds at least minCtx,
//     else the largest ubatch that does - with ctx cut to what fits;
//  3. else the smallest ubatch, with whatever ctx fits (Fits = false).
//
// Bigger ubatch means faster prompt processing and a bigger buffer; ctx is
// only given up when no ubatch can hold it.
func chooseBatching(b *bufferModel, kv string, budgetMiB float64, target, minCtx, defaultUB int) batchChoice {
	if minCtx > target {
		minCtx = target
	}
	ubs := b.UBs()
	var c batchChoice
	max := map[int]int{}
	for _, ub := range ubs {
		m := b.MaxCtx(kv, ub, 1, budgetMiB)
		max[ub] = m
		c.Frontier = append(c.Frontier, frontierPoint{ub, m})
	}
	for _, ub := range ubs {
		if max[ub] >= target {
			c.UB, c.Ctx, c.Fits = ub, target, true
			c.Reason = fmt.Sprintf("ubatch %d is the largest that holds the full ctx %d", ub, target)
			return c
		}
	}
	pick := 0
	if m, ok := max[defaultUB]; ok && m >= minCtx {
		pick = defaultUB
	} else {
		for _, ub := range ubs {
			if max[ub] >= minCtx {
				pick = ub
				break
			}
		}
	}
	if pick != 0 {
		c.UB, c.Ctx, c.Fits = pick, floorTo(max[pick], 1024), true
		c.Reason = fmt.Sprintf("no ubatch holds ctx %d here; ubatch %d holds %d", target, pick, c.Ctx)
		return c
	}
	small := ubs[len(ubs)-1]
	c.UB, c.Ctx = small, floorTo(max[small], 1024)
	c.Reason = fmt.Sprintf("not even ubatch %d holds ctx %d here (it holds %d)", small, minCtx, c.Ctx)
	return c
}

// probeBuffers loads the model at two context sizes for each ubatch size and
// builds the buffer model. Ubatch sizes are tried smallest first: a bigger
// one only ever needs more memory, so the first failure ends the climb and
// nothing riskier than a failure is attempted. The two contexts are at most
// 16384 and a quarter of that - big enough to read the slope, small enough
// that a surprising model (Inkling-2 at ubatch 1024 needs ~5 GiB there) does
// not exhaust memory. Returns nil when no ubatch could be modelled.
func probeBuffers(t probeTarget, kv string, ctxSize, batch int, ubs []int, say func(string, ...any)) (*bufferModel, []string) {
	hi := minInt(16384, ctxSize)
	lo := hi / 4
	if lo < 1024 {
		return nil, []string{fmt.Sprintf("ctx %d is too small to probe a slope", ctxSize)}
	}
	ubs = append([]int(nil), ubs...)
	sort.Ints(ubs)
	var probes []loadProbe
	var notes []string
	for i, ub := range ubs {
		if ub < 1 {
			continue
		}
		var pair [2]loadProbe
		stop := false
		for j, ctx := range []int{lo, hi} {
			say("load probe: kv %s, ubatch %d, ctx %d ...", kv, ub, ctx)
			p := runLoadProbe(t, kv, ctx, batch, ub)
			pair[j] = p
			if !p.Loaded {
				notes = append(notes, fmt.Sprintf("ubatch %d at ctx %d did not load (%v); larger ubatch sizes were not tried", ub, ctx, p.Err))
				say("  -> failed: %v", p.Err)
				stop = true
				break
			}
			say("  -> weights %.0f MiB, kv %.0f MiB, compute %.0f MiB", p.Sizes.ModelMiB, p.Sizes.KVMiB, p.Sizes.ComputeMiB)
		}
		if !stop {
			probes = append(probes, pair[0], pair[1])
		}
		if stop {
			if i == 0 {
				return nil, notes // not even the smallest ubatch loads: nothing to model
			}
			break
		}
	}
	b := buildBufferModel(kv, probes)
	return b, notes
}
